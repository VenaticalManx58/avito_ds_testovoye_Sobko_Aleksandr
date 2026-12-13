"""Past-only user sequences across all eligible catalog groups in the index."""

import numpy as np
from index_data import H, VIEW, FAV, MSG, span, starts


def _index(keys, wanted):
    idx = np.searchsorted(keys, wanted)
    if len(keys):
        idx[keys[np.minimum(idx, len(keys) - 1)] != wanted] = len(keys)
    return idx


def context(d, cut, q, h, r, i):
    """Candidate features, including when a batch only contains sampled negatives.

    The item-level sequence uses all groups to estimate dwell time. A gap of
    30 minutes begins a new session. All order statistics are computed before
    intersecting history with the candidate shortlist.
    """
    users = q["user"].astype(d.u.dtype, copy=False)
    n = len(users)
    row, p = span(np.searchsorted(d.u, users), np.searchsorted(d.u, users, side="right"))
    times = d.t[p]
    keep = times < cut
    row, p, times = row[keep], p[keep], times[keep]
    # Stable ties use the index's group/item/action order. Sort only this batch.
    width = int(np.ptp(times)) + 1 if len(times) else 1
    if n * width < 2**62 and len(times):
        order = np.argsort(row.astype(np.int64) * width + (times - times.min()), kind="stable")
    else:
        order = np.lexsort((times, row))
    row, p, times = row[order], p[order], times[order]
    kind = d.k[p]
    same = row[1:] == row[:-1]
    dt = np.where(same, np.diff(times) * 1e-6, -1.0)
    session = np.cumsum(np.r_[True, (dt < 0) | (dt >= 1800)][: len(row)], dtype=np.int32)
    group = d.eg[p] == d.g[q["a"]][row]
    is_view = kind == VIEW
    is_msg = kind == MSG
    is_fav = kind == FAV
    # Match each (row, item) with every prior action in chronological order.
    pos = np.flatnonzero(group)
    key = row[pos].astype(np.int64) * d.n + d.i[p[pos]]
    j = np.argsort(key, kind="stable")
    b = starts(key[j])
    keys = key[j[b]]
    z = pos[j]
    last = z[np.r_[b[1:], len(z)] - 1] if len(z) else z
    hi = _index(keys, r.astype(np.int64) * d.n + i)
    result = {}

    def add(name, values, missing=-1):
        buf = np.empty(len(values) + 1, dtype=np.float32)
        buf[:-1], buf[-1] = values, missing
        result["ctx_" + name] = buf[hi]

    def total(x):
        return np.add.reduceat(x, b, dtype=np.float32)

    def peak(x):
        return np.maximum.reduceat(x, b)

    def end_count(mask):
        return np.bincount(row[mask], minlength=n).cumsum()

    # Global action gaps at each view. Last event is censored, never use cut
    # as a fictitious following event. A long idle interval is not reading time.
    v = is_view[z]
    after = np.r_[dt, -1.0][z]
    valid = v & (after >= 0) & (after < 1800)
    dwell = np.where(valid, np.minimum(after, 120), 0.0)
    add("best_s", peak(dwell))
    add("mean_s", total(dwell) / np.maximum(total(valid), 1))
    add("read_views", total(valid & (after >= 12)))
    add("last_next_s", np.r_[dt, -1.0][last])
    add("last_prev_s", np.r_[-1.0, dt][last])
    add("session_end", total(v & ~valid))
    session_start = np.diff(session[z], prepend=-1) != 0
    session_start[b] = True
    add("sessions", total(session_start))
    revisit = np.diff(times[z], prepend=0) * 1e-6
    revisit[b] = 0.0
    add("revisit_s", peak(revisit))
    # Views and contacts following the most recent interaction with the item.
    add(
        "back_views",
        (end_count(group & is_view)[row[last]] - np.cumsum(group & is_view, dtype=np.int32)[last]),
    )
    add("back_global", end_count(is_view)[row[last]] - np.cumsum(is_view, dtype=np.int32)[last])
    add(
        "later_msgs",
        end_count(group & is_msg)[row[last]] - np.cumsum(group & is_msg, dtype=np.int32)[last],
    )
    add(
        "later_saves",
        end_count(group & is_fav)[row[last]] - np.cumsum(group & is_fav, dtype=np.int32)[last],
    )
    # A previous save counts only if it belongs to this buyer-item pair.
    last_saved = np.maximum.accumulate(np.where(is_fav[z], np.arange(len(z)), -1))
    first = np.repeat(b, np.diff(np.r_[b, len(z)]))
    add("after_save", total(v & (last_saved >= first)))
    latest = np.bincount(row, minlength=n).cumsum() - 1
    add("session_views", total(v & (session[z] == session[latest[row[z]]])))

    # Global contact propensity and recent geographic preference across groups.
    def by_user(name, values):
        result["ctx_" + name] = values.astype(np.float32)[r]

    def counts(mask):
        return np.bincount(row[mask], minlength=n)

    by_user("msg_rate", (counts(is_msg) + 0.5) / (counts(is_view) + 25.0))
    by_user("msg_6h", counts(is_msg & (times >= cut - 6 * H)))
    by_user("group_msg_6h", counts(group & is_msg & (times >= cut - 6 * H)))
    recent = times >= cut - 72 * H
    loc = row[recent].astype(np.int64) * (1 << 32) + d.location_id[d.i[p[recent]]]
    s = np.argsort(loc, kind="stable")
    a = starts(loc[s])
    iloc = _index(loc[s[a]], r.astype(np.int64) * (1 << 32) + d.location_id[i])
    w = np.exp2(-(cut - times[recent]) / (24 * H)) * (1 + 3 * is_fav[recent] + 10 * is_msg[recent])
    sw = np.bincount(row[recent], weights=w, minlength=n)
    weight = np.add.reduceat(w[s], a)
    result["ctx_local_share"] = np.r_[weight / (sw[row[recent][s[a]]] + 1.0), 0.0].astype(
        np.float32
    )[iloc]
    return result
