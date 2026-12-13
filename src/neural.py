"""небольшая сеть для ранжирования списка на NumPy."""

import os
from pathlib import Path

import numpy as np


SEED = 17391
WIDTH = 48
HIDDEN = 16
EPOCHS = 8
BATCH = 96  # целые запросы, без отбора отдельных кандидатов внутри списка


def _groups(ptr, n, threads):
    # ограничиваем число потоков библиотеки Accelerate на macOS, если лимит ещё не задан.
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", str(threads))
    ptr = np.asarray(ptr, dtype=np.int64)
    if ptr[0] != 0 or ptr[-1] != n or (np.diff(ptr) < 0).any():
        raise ValueError("Invalid group offsets")
    return ptr[:-1][np.diff(ptr) > 0]


def _transform(raw):
    # знаковый log1p обрабатывает счётчики, давность, отношения и разности.
    z = np.array(raw, dtype=np.float32, order="C", copy=True)
    if z.min() < 0:
        np.log1p(np.abs(z), out=z)
        np.copysign(z, raw, out=z)
    else:
        np.log1p(z, out=z)
    return z


def _scale(x, mean, scale):
    x -= mean
    x *= scale
    np.clip(x, -6.0, 6.0, out=x)
    return x


def _forward(x, first, weights):
    w1, b1, w2, wc, b2, w3 = weights
    lens = np.diff(np.r_[first, len(x)])
    h = x @ w1
    h += b1
    np.maximum(h, 0, out=h)
    # один вектор контекста на список, не зависящий от перестановки кандидатов.
    context = np.add.reduceat(h, first, axis=0)
    context /= lens[:, None]
    v = h @ w2
    v += np.repeat(context @ wc + b2, lens, axis=0)
    np.maximum(v, 0, out=v)
    return v @ w3, (h, context, v, lens)


def _grad(x, first, target, weights):
    logits, (h, context, v, lens) = _forward(x, first, weights)
    logits -= np.repeat(np.maximum.reduceat(logits, first), lens)
    prob = np.exp(logits)
    prob /= np.repeat(np.add.reduceat(prob, first), lens)
    # вес запроса равен единице независимо от числа положительных контактов.
    pos = target > 0
    loss = -np.dot(target[pos], np.log(np.maximum(prob[pos], 1e-30)))
    delta = (prob - target) / len(first)
    _, _, w2, wc, _, w3 = weights
    g3 = v.T @ delta
    dv = delta[:, None] * w3
    dv *= v > 0
    pooled = np.add.reduceat(dv, first, axis=0)
    dh = dv @ w2.T
    dc = pooled @ wc.T
    dc /= lens[:, None]
    dh += np.repeat(dc, lens, axis=0)
    dh *= h > 0
    grads = (x.T @ dh, dh.sum(axis=0), h.T @ dv, context.T @ pooled, pooled.sum(axis=0), g3)
    return grads, loss


def fit(x, y, ptr, names, path, threads=5):
    """обучение на целых списках с сохранением neural.npz; списки без попаданий не дают потерь."""
    first = _groups(ptr, len(x), threads)
    y = np.asarray(y, np.float32).reshape(-1)
    if x.shape != (len(y), len(names)):
        raise ValueError("Incompatible feature and label dimensions")
    lens = np.diff(np.r_[first, len(x)])
    counts = np.add.reduceat(y, first)
    good = (counts > 0) & (counts < lens)
    if not good.any():
        raise ValueError("No lists with both positive and negative candidates")
    first, lens, counts = first[good], lens[good], counts[good]
    rng = np.random.default_rng(SEED)
    # выбираем случайно: периодический отбор может сместить списки одинаковой длины.
    sample_idx = np.sort(rng.choice(len(x), size=min(len(x), 100000), replace=False))
    sample = _transform(x[sample_idx])
    mean = sample.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = 1.0 / np.maximum(sample.std(axis=0, dtype=np.float64).astype(np.float32), 0.005)
    del sample

    # сохраняем преобразованные строки; исходную матрицу оставляем для CatBoost.
    data = np.empty(x.shape, dtype=np.float32)
    for i in range(0, len(x), 65536):
        data[i : i + 65536] = _scale(_transform(x[i : i + 65536]), mean, scale)

    def init(d, k):
        return rng.standard_normal((d, k), dtype=np.float32) * np.float32((2.0 / d) ** 0.5)

    params = (
        init(len(names), WIDTH),
        np.zeros(WIDTH, np.float32),
        init(WIDTH, HIDDEN),
        0.5 * init(WIDTH, HIDDEN),
        np.zeros(HIDDEN, np.float32),
        0.3 * init(HIDDEN, 1).ravel(),
    )
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(len(first))
        loss = 0.0
        lr = 0.0025 * (1.0 - 0.85 * (epoch / (EPOCHS - 1)) ** 2)
        for start in range(0, len(order), BATCH):
            group = order[start : start + BATCH]
            sizes = lens[group]
            offsets = np.r_[0, sizes.cumsum()]
            idx = np.arange(offsets[-1]) + np.repeat(first[group] - offsets[:-1], sizes)
            target = y[idx] / np.repeat(counts[group], sizes)
            grads, ce = _grad(data[idx], offsets[:-1], target, params)
            loss += float(ce)
            step += 1
            # шаг Adam с поправкой смещения.
            eta = lr * (1 - 0.999**step) ** 0.5 / (1 - 0.9**step)
            for w, a, b, g in zip(params, m, v, grads):
                a *= 0.9
                a += 0.1 * g
                b *= 0.999
                b += 0.001 * g * g
                w -= eta * a / (np.sqrt(b) + 1e-8)
        print(
            f"Listwise epoch {epoch + 1}/{EPOCHS}  queries={len(first)}  CE={loss / len(first):.5f}",
            flush=True,
        )
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path / "neural.npz", *params, names=np.asarray(names), mean=mean, scale=scale)


def score(x, ptr, names, path, threads=5):
    """оценка каждого кандидата в порядке входного списка."""
    first = _groups(ptr, len(x), threads)
    with np.load(Path(path) / "neural.npz", allow_pickle=False) as f:
        if f["names"].tolist() != list(names):
            raise ValueError("Incompatible neural feature names")
        params = tuple(f[f"arr_{j}"] for j in range(6))
        mean, scale = f["mean"], f["scale"]
    out = np.empty(len(x), np.float32)
    ends = np.r_[first, len(x)]
    for j in range(0, len(first), 256):
        a, b = first[j], ends[min(j + 256, len(first))]
        z = _scale(_transform(x[a:b]), mean, scale)
        out[a:b] = _forward(z, first[j : j + 256] - a, params)[0]
    return out
