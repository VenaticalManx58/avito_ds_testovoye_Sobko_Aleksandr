"""Listwise ranking ensemble. Torch CPU, no feature lookup at model time."""

from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SEEDS = (71341, 81109)
BATCH = 192
EPOCHS = 6
WIDTH = 48
HEAD = 16
TAIL = 40


class ListModel(nn.Module):
    """Attention pooling over a list followed by a gated residual interaction."""

    def __init__(self, d):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(d, WIDTH), nn.LayerNorm(WIDTH), nn.SiLU())
        self.att = nn.Linear(WIDTH, 1, bias=False)
        self.context = nn.Linear(WIDTH, WIDTH)
        self.cross = nn.Linear(WIDTH, WIDTH)
        self.out = nn.Sequential(
            nn.Linear(WIDTH, 24), nn.SiLU(), nn.Dropout(0.10), nn.Linear(24, 1, bias=False)
        )

    def forward(self, x, mask):
        h = self.encode(x)
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e9).softmax(dim=1)
        ctx = (h * a.unsqueeze(-1)).sum(dim=1, keepdim=True)
        u = h + h * torch.tanh(self.cross(h) + self.context(ctx))
        return self.out(u).squeeze(-1).masked_fill(~mask, -1e9)


def _bounds(ptr, n):
    ptr = np.asarray(ptr, np.int64)
    size = np.diff(ptr)
    if ptr[0] != 0 or ptr[-1] != n or (size < 0).any():
        raise ValueError("Invalid group offsets")
    return ptr[:-1][size > 0], size[size > 0]


def _gather(raw, idx):
    # Wrap the source without copying it. Gather and transform only this mini-batch.
    x = torch.from_numpy(raw).index_select(0, torch.from_numpy(idx.ravel()))
    x = x.float().view(*idx.shape, raw.shape[1])
    return x.abs().log1p_().copysign_(x)


def _batches(rng, first, size, y):
    order = rng.permutation(len(first))
    for j in range(0, len(order), BATCH):
        q = order[j : j + BATCH]
        lens = size[q, None]
        rank = np.arange(lens.max())[None, :]
        rows = np.minimum(rank, lens - 1) + first[q, None]
        valid = rank < lens
        target = (y[rows] > 0) & valid
        # Always keep positives and the first HEAD source candidates. Sample
        # at most TAIL other negatives, uniformly without replacement per list.
        tail = valid & (rank >= HEAD)
        cand = tail & ~target
        nneg = cand.sum(axis=1, keepdims=True)
        width = min(rows.shape[1], HEAD + TAIL + int(target.sum(axis=1).max()))
        priority = rng.random(rows.shape, dtype=np.float32)
        priority[~cand] = 2.0
        priority[valid & ~cand] = -1.0
        chosen = np.argpartition(priority, width - 1, axis=1)[:, :width]
        idx = np.take_along_axis(rows, chosen, axis=1)
        n = lens - np.maximum(0, nneg - TAIL)
        # Keep exactly n: argpartition has no ordering guarantees inside its prefix.
        selected = np.take_along_axis(priority, chosen, axis=1)
        mask = np.empty_like(selected, dtype=bool)
        np.put_along_axis(mask, selected.argsort(axis=1), np.arange(width)[None, :] < n, axis=1)
        # Correct the sampled logits for differential retention of negatives.
        shift = np.log(np.maximum(1.0, nneg / TAIL)) * (chosen >= HEAD)
        labels = (y[idx] > 0) & mask
        yield (
            idx,
            torch.from_numpy(mask),
            torch.from_numpy(labels),
            torch.from_numpy(shift.astype("f")),
        )


def fit(x, y, ptr, names, path, threads=6):
    torch.set_num_threads(threads)
    first, sizes = _bounds(ptr, len(x))
    y = np.asarray(y).reshape(-1)
    if x.shape != (len(y), len(names)):
        raise ValueError("Feature mismatch")
    hits = np.add.reduceat(y, first, dtype=np.int64)
    keep = (hits > 0) & (hits < sizes)
    if not keep.any():
        raise ValueError("No lists with both positive and negative candidates")
    first, sizes = first[keep], sizes[keep]
    rng = np.random.default_rng(SEEDS[0])
    subset = np.sort(rng.choice(len(x), size=min(len(x), 90000), replace=False))
    std, mean = torch.std_mean(_gather(x, subset), dim=0, correction=0)
    scale = std.clamp_min(0.005).reciprocal()
    saved = dict(names=list(map(str, names)), mean=mean, scale=scale, states=[])
    for run, seed in enumerate(SEEDS):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = ListModel(x.shape[1])
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.025)
        for epoch in range(EPOCHS):
            losses = []
            for group in opt.param_groups:
                group["lr"] = (0.003, 0.003, 0.0025, 0.0017, 0.001, 0.0005)[epoch]
            for idx, mask, positive, correction in _batches(rng, first, sizes, y):
                z = _gather(x, idx).sub_(mean).mul_(scale).clamp_(-6.0, 6.0)
                logits = model(z, mask) + correction
                if run == 0:
                    # ListNet with uniform mass over relevant candidates.
                    cost = -logits.log_softmax(dim=1)
                else:
                    # One positive vs all negatives, without competition
                    # between a buyer's different positive contacts.
                    neg = logits.masked_fill(positive, -1e9).logsumexp(dim=1, keepdim=True)
                    cost = F.softplus(neg - logits)
                loss = ((cost * positive).sum(dim=1) / positive.sum(dim=1)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                losses.append(loss.item())
            print(f"Deep {run + 1} epoch {epoch + 1}  loss {np.mean(losses):.5f}", flush=True)
        saved["states"].append(model.state_dict())
    Path(path).mkdir(parents=True, exist_ok=True)
    torch.save(saved, Path(path) / "deep.pt")


@torch.inference_mode()
def score(x, ptr, names, path, threads=6):
    """Mean logits of both models for each item in its supplied candidate list."""
    torch.set_num_threads(threads)
    saved = torch.load(Path(path) / "deep.pt", map_location="cpu", weights_only=True)
    if list(names) != saved["names"]:
        raise ValueError("Feature mismatch")
    first, sizes = _bounds(ptr, len(x))
    models = []
    for state in saved["states"]:
        model = ListModel(len(names))
        model.load_state_dict(state)
        models.append(model.eval())
    scores = np.empty(len(x), np.float32)
    order = np.argsort(sizes, kind="stable")
    for start in range(0, len(order), 384):
        q = order[start : start + 384]
        n = sizes[q, None]
        j = np.arange(n.max())[None, :]
        valid = j < n
        idx = first[q, None] + np.minimum(j, n - 1)
        mask = torch.from_numpy(valid)
        z = _gather(x, idx).sub_(saved["mean"]).mul_(saved["scale"]).clamp_(-6.0, 6.0)
        logits = sum(model(z, mask) for model in models) / len(models)
        scores[idx[valid]] = logits.numpy()[valid]
    return scores
