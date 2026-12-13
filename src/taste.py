"""профиль покупателя в пространстве статистик объявлений до отсечения."""

import numpy as np
from recommend import lookup


def taste(d, cut, q, h, p, r, i):
    """сравниваем кандидата с прошлым выбором покупателя, исключая совпадение с самим собой."""
    r, i = np.asarray(r, np.intp), np.asarray(i, np.intp)
    n = len(q["a"])
    hr, item = h["r"], h["item"]
    hi = lookup(h["key"], r.astype(np.int64, copy=False) * d.n + i)
    seen = np.flatnonzero(hi < len(item))
    match = hi[seen]
    ai = lookup(h["key"], np.arange(n, dtype=np.int64) * d.n + q["a"])
    ar = np.flatnonzero(ai < len(item))

    def measures(ids, hit, ix):
        # вычитаем собственные события покупателя из общих счётчиков.
        # прошлый контакт не должен автоматически добавлять единицу в профиль сообщений.
        u = p["users"][ids].astype(np.float32)
        m = p["msg"][ids].astype(np.float32)
        v = p["views"][ids].astype(np.float32)
        fav = p["fav"][ids].astype(np.float32)
        u[hit] -= 1
        m[hit] -= h["blocked"][ix]
        v[hit] -= h["seen"][ix]
        fav[hit] -= h["saved"][ix]
        return {
            "audience": np.log1p(u),
            "contacts": np.log1p(m),
            "rate": np.log((m + 0.4) / (v + 20)),
            "save_rate": np.log((fav + 1) / (v + 15)),
            "age": np.log1p(np.minimum(p["oldest_h"][ids], 720) / 6),
            "trend": np.log(
                (p["views_1d"][ids].astype(np.float32) + 1)
                / (p["views_3d"][ids].astype(np.float32) + 3)
            ),
        }

    hist = measures(item, slice(None), slice(None))
    anchor = measures(q["a"], ar, ai[ar])
    cand = measures(i, seen, match)

    def sums(x):
        return np.bincount(hr, weights=x, minlength=n).astype(np.float32)

    decay = np.exp2(-h["recent_h"] / 96)
    msg = h["blocked"] * decay
    saved = (h["saved"] > 0) * decay
    weight = (1 + np.log1p(h["seen"])) * decay + 4 * msg + 2 * saved
    # добавляем опору с единичным весом, чтобы профиль был определён и у нового покупателя.
    mass = sums(weight) + 1
    msg_mass, save_mass = sums(msg), sums(saved)
    out = {}
    distances = [np.zeros(len(i), np.float32) for _ in range(3)]
    for name in hist:
        y, z, ref = hist[name], cand[name], anchor[name]
        mean = (sums(weight * y) + ref) / mass
        delta = z - mean[r]
        # исключение кандидата из среднего меняет масштаб его отклонения.
        delta[seen] *= mass[hr[match]] / (mass[hr[match]] - weight[match])
        out["taste_delta_" + name] = delta
        # опора сглаживает профиль при малом числе сообщений или сохранений.
        cm = (sums(msg * y) + 0.25 * ref) / (msg_mass + 0.25)
        sm = (sums(saved * y) + 0.25 * ref) / (save_mass + 0.25)
        da = np.abs(z - ref[r])
        dm = cm[r] - z
        ds = np.abs(z - sm[r])
        ds[seen] *= (save_mass[hr[match]] + 0.25) / (save_mass[hr[match]] + 0.25 - saved[match])
        distances[0] += da
        distances[1] += np.abs(dm)
        distances[2] += ds
        if name in ("audience", "rate"):
            out["taste_anchor_" + name] = da
            out["taste_contact_" + name] = dm

    for key, dist in zip(("anchor", "contact", "saved"), distances):
        out["taste_distance_" + key] = dist
    out["taste_other_rate"] = cand["rate"]
    out["taste_other_save_rate"] = cand["save_rate"]

    # находим локацию с наибольшим весом контактов и избранного.
    intent = 3 * msg + saved
    positive = np.flatnonzero(intent > 0)
    key = hr[positive].astype(np.int64) * (1 << 32) + d.location_id[item[positive]]
    _, pos, inv = np.unique(key, return_index=True, return_inverse=True)
    loc_weight = np.bincount(inv, weights=intent[positive], minlength=len(pos))
    sample = positive[pos]
    loc_row = hr[sample]
    top = np.zeros(n, np.float32)
    place = np.zeros(n, d.location_id.dtype)
    # при равных весах выбираем больший знаковый идентификатор локации.
    j = np.lexsort((loc_weight, loc_row))
    j = j[np.r_[loc_row[j][1:] != loc_row[j][:-1], True][: len(j)]]
    top[loc_row[j]] = loc_weight[j]
    place[loc_row[j]] = d.location_id[item[sample[j]]]
    out["taste_local_intent"] = (top / (1 + sums(intent)))[r] * (place[r] == d.location_id[i])
    return out
