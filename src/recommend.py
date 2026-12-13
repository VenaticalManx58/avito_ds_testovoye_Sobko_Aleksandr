"""поиск кандидатов и признаки ранжирования на временном срезе."""

import numpy as np
from index_data import DAY, H, VIEW, FAV, MSG, span, starts, ug

INT = np.int32
FLOAT = np.float32
I64 = np.int64


def count(rows, size):
    return np.bincount(rows, minlength=size).astype(INT)


def lookup(keys, wanted):
    """позиции ключей в отсортированном массиве; последняя фиктивная строка означает пропуск."""
    j = np.searchsorted(keys, wanted)
    if len(keys):
        j[keys[np.minimum(j, len(keys) - 1)] != wanted] = len(keys)
    return j


def popularity(d, cut):
    """статистики до отсечения по блокам объявлений, включая объявления без событий."""
    columns = "users views fav msg events_1h events_6h views_1d fav_1d msg_1d views_3d fav_3d msg_3d".split()
    out = {k: np.zeros(d.n, INT) for k in columns}
    out.update({k: np.full(d.n, 9999, FLOAT) for k in ["oldest_h", "latest_h", "last_msg_h"]})
    for k in [
        "reach_6h",
        "reach_1h",
        "reach_24h",
        "msg_6h",
        "fav_6h",
        "deep_views",
        "user_converts",
        "revisits",
    ]:
        out[k] = np.zeros(d.n, np.int32)
    for left in range(0, d.n, 800_000):
        pos = d.idx[d.ptr[left] : d.ptr[min(d.n, left + 800_000)]]
        pos = pos[d.t[pos] < cut]
        if len(pos) == 0:
            continue
        i = d.i[pos]
        h = (cut - d.t[pos]) / H
        v, f, m = [d.k[pos] == k for k in [VIEW, FAV, MSG]]
        ix = starts(i)
        items = i[ix]
        distinct = np.r_[True, (i[1:] != i[:-1]) | (d.u[pos[1:]] != d.u[pos[:-1]])]
        for name, mask in zip(
            columns,
            [
                distinct,
                v,
                f,
                m,
                h <= 1,
                h <= 6,
                v & (h <= 24),
                f & (h <= 24),
                m & (h <= 24),
                v & (h <= 72),
                f & (h <= 72),
                m & (h <= 72),
            ],
        ):
            out[name][items] = np.add.reduceat(mask, ix, dtype=INT)
        out["oldest_h"][items] = np.maximum.reduceat(h, ix)
        out["latest_h"][items] = np.minimum.reduceat(h, ix)
        out["last_msg_h"][items] = np.minimum.reduceat(np.where(m, h, 9999.0), ix)

        # уникальная аудитория уменьшает влияние повторных обновлений страницы на тренд.
        first = np.flatnonzero(distinct)
        last = np.r_[first[1:], len(pos)] - 1
        new_item = starts(i[first])
        for hours, name in [(1, "reach_1h"), (6, "reach_6h"), (24, "reach_24h")]:
            out[name][items] = np.add.reduceat(h[last] <= hours, new_item, dtype=INT)
        out["msg_6h"][items] = np.add.reduceat(m & (h <= 6), ix, dtype=INT)
        out["fav_6h"][items] = np.add.reduceat(f & (h <= 6), ix, dtype=INT)
        out["revisits"][items] = np.add.reduceat((h[first] - h[last]) > 0.5, new_item, dtype=INT)
        # события после отсечения не используются, включая их время.
        valid = pos[d.k[pos] == VIEW]
        nxt = np.minimum(valid + 1, len(d.t) - 1)
        same = (d.ugid[nxt] == d.ugid[valid]) & (d.t[nxt] < cut)
        longread = (
            same & (d.t[nxt] - d.t[valid] >= 15_000_000) & (d.t[nxt] - d.t[valid] <= 300_000_000)
        )
        deep = np.zeros(len(v), bool)
        deep[v] = longread
        out["deep_views"][items] = np.add.reduceat(deep, ix, dtype=INT)
        out["user_converts"][items] = np.add.reduceat(
            (h[first] - h[last] > 1) & np.maximum.reduceat(m, first), new_item, dtype=INT
        )

    # целочисленные оценки дают устойчивые равенства; веса по давности — 12, 4 и 1.
    def engagement(s):
        return out["views" + s] + 3 * out["fav" + s] + 10 * out["msg" + s]

    out["pop"] = 8 * engagement("_1d") + 3 * engagement("_3d") + engagement("")
    # при равной популярности внутри группы сохраняем порядок знаковых item_id.
    top = np.empty(d.n, INT)
    rank = np.empty(d.n, INT)
    for a, b in zip(d.gs[:-1], d.gs[1:]):
        order = np.argsort(-out["pop"][a:b], kind="stable")
        top[a:b] = order + a
        rank[order + a] = np.arange(1, b - a + 1)
    out["pop_rank"] = rank
    return out, top


def by_row(row, score, item):
    """сортировка внутри запроса; при равном счёте первым идёт меньший знаковый item_id."""
    order = np.lexsort((item, -score, row))
    boundary = starts(row[order])
    rank = np.arange(len(order), dtype=INT) - np.repeat(
        boundary.astype(INT), np.diff(np.r_[boundary, len(order)])
    )
    return order, rank


def personal(d, cut, q):
    """признаки прошлых действий по паре «запрос — объявление», включая запрещённые объявления."""
    a = q["a"]
    ix = lookup(d.uk, ug(q["user"], d.g[a]))
    ok = np.flatnonzero(ix < len(d.uk))
    r, p = span(d.us[ix[ok]], d.us[ix[ok] + 1])
    mask = d.t[p] < cut
    r, p = ok[r[mask]].astype(INT), p[mask]
    uid = r.astype(I64) * d.n + d.i[p]
    j = np.argsort(uid, kind="stable")
    b = starts(uid[j])
    key = uid[j[b]]
    t = d.t[p]
    age = (cut - t) / H
    # пауза до следующего действия в группе ограничена отсечением и верхним пределом.
    next_t = np.full(len(p), cut, I64)
    same = r[1:] == r[:-1]
    next_t[:-1][same] = t[1:][same]
    dwell = np.minimum((next_t - t) * 1.0e-6, 300)

    def total(x):
        return np.add.reduceat(x[j], b, dtype=FLOAT)

    def best(x):
        return np.maximum.reduceat(x[j], b).astype(FLOAT)

    def recent(x):
        return np.minimum.reduceat(x[j], b).astype(FLOAT)

    v, f, m = [d.k[p] == k for k in [VIEW, FAV, MSG]]
    h = dict(
        seen=total(v),
        saved=total(f),
        blocked=total(m),
        recent_h=recent(age),
        first_h=best(age),
        favorite_h=recent(np.where(f, age, 9999.0)),
        n_6h=total(age <= 6),
        n_24h=total(age <= 24),
        dwell_s=best(dwell * v),
        total_dwell_s=total(dwell * v),
        gap_h=recent(np.abs(q["at"][r] - t) / H),
    )
    h["interest"] = (1 + np.log1p(h["seen"])) * np.exp2(-h["recent_h"] / 36) + 3 * np.log1p(
        h["saved"]
    ) * np.exp2(-h["favorite_h"] / 144)
    # сначала определяем личный порядок истории, затем объединяем источники.
    h["r"] = (key // d.n).astype(INT)
    h["item"] = (key % d.n).astype(INT)
    h["key"] = key
    return h


def targets(d, cut, q):
    """все допустимые первые контакты следующих суток, независимо от пула кандидатов."""
    # в индексе хранится только первое наблюдаемое сообщение по паре покупателя и объявления.
    pos = np.flatnonzero((d.k == MSG) & (d.t >= cut) & (d.t < cut + DAY))
    keys = ug(q["user"], d.g[q["a"]])
    j = np.argsort(keys)
    assert len(np.unique(keys)) == len(keys)
    k = lookup(keys[j], ug(d.u[pos], d.eg[pos]))
    ok = k < len(keys)
    row = j[k[ok]]
    item = d.i[pos[ok]]
    keep = item != q["a"][row]
    truth = np.unique(row[keep].astype(I64) * d.n + item[keep])
    return truth, count(truth // d.n, len(keys))


def locations(d, top):
    # устойчивая сортировка сохраняет порядок популярности внутри локации.
    k = d.g[top].astype(I64) * (1 << 32) + d.location_id[top]
    j = np.argsort(k, kind="stable")
    b = starts(k[j])
    return k[j[b]], np.r_[b, len(j)], top[j]


def take_feature(a, j, default=0.0):
    return np.r_[a, np.asarray([default], dtype=a.dtype)][j]
