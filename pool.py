"""Generate a broad pool from graph, personal interactions and geo-aware trends."""

from pathlib import Path
import ctypes
import os
import subprocess
import numpy as np
from context import context
from index_data import DAY, H, span, starts
from recommend import personal, count, locations, lookup, take_feature, by_row
import stats
from taste import taste

MAXOUT = 641
FIELDS = "hist_rank links weighted max_link knn common user_norm seconds36 adjacent forward cf_fav cf_msg v2m min_gap_s min_age_h a_links a_weight a_adjacent seed_msg seed_save a_v2m seeds path_score path_rank geo_rank cross_links cross_weight fast_forward".split()
FIELDS += "affinity best_affinity session_weight resource recent_affinity many_common directed_recent own_msg own_save intent_affinity recent_session distant best_fresh near_query same_minute anchor_affinity walk intent_match paired_msg paired_save trusted_msg diffusion diffusion_rank cn donors donor_norm near_day early_hot reverse_close short_match msg_donors contact_similarity".split()
INT, LONG, FLOAT = np.int32, np.int64, np.float32


def kernel(folder):
    folder.mkdir(exist_ok=True, parents=True)
    file = (folder / "neighbors.so").resolve()
    src = Path(__file__).with_name("neighbors.cpp")
    if not file.exists() or file.stat().st_mtime_ns < src.stat().st_mtime_ns:
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-O3",
                "-std=c++17",
                "-pthread",
                "-shared",
                "-fPIC",
                str(src),
                "-o",
                str(file),
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(file))
    if lib.feature_count() != len(FIELDS):
        raise ValueError("Recompile the kernel for this feature layout")
    fn = lib.expand
    fn.restype = ctypes.c_int
    return fn


def ptr(row, n):
    return np.r_[0, np.bincount(row, minlength=n).cumsum()].astype(INT)


def geos(d, q, h, loc):
    # Anchor locality plus the two strongest other localities in this buyer/group.
    keys, lp, order = loc
    a = q["a"]
    ll = np.zeros((len(a), 3), INT)
    rr = np.zeros_like(ll)
    z = np.searchsorted(keys, d.g[a].astype(LONG) * (1 << 32) + d.location_id[a])
    ll[:, 0], rr[:, 0] = lp[z], lp[z + 1]
    sel = d.location_id[h["item"]] != d.location_id[a][h["r"]]
    row = h["r"][sel]
    item = h["item"][sel]
    key = row.astype(LONG) * (1 << 32) + d.location_id[item]
    j = np.argsort(key, kind="stable")
    b = starts(key[j])
    mass = np.add.reduceat((h["interest"][sel] + 4 * h["blocked"][sel] + 0.1)[j], b)
    sr, si = row[j[b]], item[j[b]]
    j, rk = by_row(sr, mass, si)
    keep = rk < 2
    rows, items, cols = sr[j[keep]], si[j[keep]], rk[keep] + 1
    z = np.searchsorted(keys, d.g[items].astype(LONG) * (1 << 32) + d.location_id[items])
    ll[rows, cols], rr[rows, cols] = lp[z], lp[z + 1]
    return ll, rr


def expand(d, cut, q, h, pop, top, hot, loc, fn, threads):
    if not 1 <= threads <= 128:
        raise ValueError("threads must be between 1 and 128")
    a = q["a"]
    n = len(a)
    g = d.g[a]
    row, item = h["r"], h["item"]
    pref = (
        0.65
        + np.log1p(h["seen"])
        + 1.6 * np.log1p(h["saved"])
        + 2.6 * h["blocked"]
        + 0.25 * np.log1p(h["dwell_s"] / 10)
    ) * np.exp2(-h["recent_h"] / 96.0)
    is_anchor = item == a[row]
    pref = np.where(is_anchor, 6.0, pref)
    order, rk = by_row(row, pref, item)
    chosen = order[rk < 42]
    # Explicit anchor seed also for a new buyer without a matching event.
    chosen = chosen[~is_anchor[chosen]]
    sr = np.r_[np.arange(n, dtype=INT), row[chosen]]
    si = np.r_[a, item[chosen]]
    sw = np.r_[np.full(n, 2.1, dtype=FLOAT), np.clip(pref[chosen], 0.08, 4.0)]
    own = np.r_[
        np.zeros(n, INT),
        np.where(h["blocked"][chosen] > 0, 2, (h["saved"][chosen] > 0).astype(INT)),
    ].astype(INT)
    sa = np.r_[(cut - q["at"]) / H, h["recent_h"][chosen]]
    ai = lookup(h["key"], np.arange(n, dtype=LONG) * d.n + a)
    own[:n] = np.where(take_feature(h["blocked"], ai) > 0, 2, take_feature(h["saved"], ai) > 0)
    # Up to sixteen more seeds in the same category but a different region.
    u = q["user"]
    cr, z = span(np.searchsorted(d.u, u), np.searchsorted(d.u, u, side="right"))
    keep = (d.t[z] < cut) & (d.eg[z] != g[cr]) & (d.cat[d.eg[z]] == d.cat[g][cr])
    cr, z = cr[keep], z[keep]
    ci = d.i[z]
    cw = np.exp2(-(cut - d.t[z]) / (96 * H)) * np.array([0.7, 1.3, 1.8])[d.k[z]]
    key = cr.astype(LONG) * d.n + ci
    j = np.argsort(key, kind="stable")
    b = starts(key[j])
    cross_age = np.minimum.reduceat((cut - d.t[z[j]]) / H, b)
    cross_intent = np.maximum.reduceat(d.k[z[j]], b)
    cw = np.maximum.reduceat(cw[j], b)
    ci, cr = ci[j[b]], cr[j[b]]
    jj, rk = by_row(cr, cw, ci)
    jj = jj[rk < 16]
    sr = np.r_[sr, cr[jj]]
    si = np.r_[si, ci[jj]]
    sw = np.r_[sw, cw[jj]]
    own = np.r_[own, cross_intent[jj]]
    sa = np.r_[sa, cross_age[jj]]
    sort = np.argsort(sr, kind="stable")
    history, _ = by_row(row, h["interest"], item)
    ll, rr = geos(d, q, h, loc)
    ids = np.empty((n, MAXOUT), INT)
    xf = np.empty((n, MAXOUT, len(FIELDS)), FLOAT)
    length = np.empty(n, INT)
    arrays = [
        d.i,
        d.u,
        d.t,
        d.k,
        d.ptr,
        d.idx,
        d.ugid,
        d.us,
        pop["users"],
        q["user"],
        a,
        d.gs[g].astype(INT),
        d.gs[g + 1].astype(INT),
        ptr(sr, n),
        si[sort],
        sw[sort].astype(FLOAT),
        ptr(row, n),
        item[history],
        h["blocked"][history].astype(INT),
        top,
        hot,
        loc[2],
        ll,
        rr,
        ids,
        xf,
        length,
        np.array([len(d.uk)], INT),
        own[sort].astype(INT),
        sa[sort].astype(FLOAT),
    ]
    arrays = [np.ascontiguousarray(v) for v in arrays]
    for j, x in enumerate(arrays):
        expect = {2: LONG, 3: np.uint8, 15: FLOAT, 25: FLOAT, 29: FLOAT}.get(j, INT)
        assert x.dtype == expect, (j, x.dtype)
    rc = fn(
        n, threads, MAXOUT, ctypes.c_int64(cut), *[ctypes.c_void_p(x.ctypes.data) for x in arrays]
    )
    assert not rc
    out, pos = span(np.arange(n, dtype=INT) * MAXOUT, np.arange(n, dtype=INT) * MAXOUT + length)
    i = ids.ravel()[pos]
    graph = xf.reshape(-1, len(FIELDS))[pos].T.copy()
    # Invariant checks apply to every generated pool before learning or scoring.
    blocked = h["key"][h["blocked"] > 0]
    na = count(blocked // d.n, n)
    ab = lookup(blocked, np.arange(n, dtype=LONG) * d.n + a) < len(blocked)
    expect = np.minimum(100, np.diff(d.gs)[g] - 1 - na + ab)
    assert np.array_equal(np.minimum(100, length), expect)
    assert (i != a[out]).all() and (d.g[i] == g[out]).all()
    assert (lookup(blocked, out.astype(LONG) * d.n + i) == len(blocked)).all()
    return out, i, graph


def design(d, cut, q, h, p, r, i, graph):
    n = len(q["a"])
    a = q["a"][r]
    f = dict(zip(FIELDS, graph))
    f.update({k: v[i] for k, v in p.items()})
    hi = lookup(h["key"], r.astype(LONG) * d.n + i)
    for k in (
        "seen",
        "saved",
        "recent_h",
        "first_h",
        "favorite_h",
        "n_6h",
        "n_24h",
        "gap_h",
        "dwell_s",
        "total_dwell_s",
        "interest",
    ):
        f[k] = take_feature(h[k], hi, 9999 if k.endswith("_h") else 0)
    f["span_h"] = f["first_h"] - f["recent_h"]
    f["trend"] = (f["views_1d"] + 1.0) / (f["views_3d"] + 3.0)
    f["rate"] = (f["msg"] + 0.5) / (f["views"] + 25.0)
    f["rate_3d"] = (f["msg_3d"] + 0.3) / (f["views_3d"] + 15.0)
    f["fav_rate"] = (f["fav"] + 1.0) / (f["views"] + 12.0)
    f["repeat"] = (f["views"] + 2.0) / (f["users"] + 2.0)
    f["same_loc"] = d.location_id[a] == d.location_id[i]
    f["size"] = np.diff(d.gs)[d.g[a]]
    f["a_users"] = p["users"][a]
    f["a_pop"] = p["pop"][a]
    f["a_age_h"] = ((cut - q["at"]) / H)[r]
    f["a_share"] = f["a_links"] / (f["a_users"] + 1.0)
    f["b_share"] = f["a_links"] / (f["users"] + 1.0)
    f["cf_share"] = f["links"] / (f["users"] + 1.0)
    f["cf_norm"] = f["knn"] / np.sqrt(f["users"] + 2.0)
    f["jaccard"] = f["a_links"] / (f["a_users"] + f["users"] + 1.0 - f["a_links"])
    f["a_cos"] = f["a_links"] / np.sqrt((f["a_users"] + 1.0) * (f["users"] + 1.0))
    anchor_idx = lookup(h["key"], np.arange(n, dtype=LONG) * d.n + q["a"])
    for k in ("seen", "saved", "blocked"):
        f["anchor_" + k] = take_feature(h[k], anchor_idx)[r]
        f["group_" + k] = np.bincount(h["r"], weights=h[k], minlength=n)[r]
    f["group_items"] = count(h["r"], n)[r]
    f["overlap"] = f["seeds"] / (1.0 + np.minimum(24, f["group_items"]))
    lk = h["r"].astype(LONG) * (1 << 32) + d.location_id[h["item"]]
    uk, inv = np.unique(lk, return_inverse=True)
    ix = lookup(uk, r.astype(LONG) * (1 << 32) + d.location_id[i])
    for name, val in [
        ("loc_items", None),
        ("loc_msgs", h["blocked"]),
        ("loc_interest", h["interest"]),
    ]:
        f[name] = take_feature(np.bincount(inv, weights=val, minlength=len(uk)), ix)
    f.update(context(d, cut, q, h, r, i))
    f.update(taste(d, cut, q, h, p, r, i))
    f["common_per_buyer"] = f["links"] / (f["cn"] + 1.0)
    f["donor_share"] = f["cn"] / (f["users"] + 2.0)
    f["soft_transition"] = f["msg_donors"] / (f["cn"] + 3.0)
    f["walk_norm"] = f["walk"] / (1.0 + f["users"]) ** 0.5
    f["penetration"] = (f["reach_6h"] + 0.5) / (f["users"] + 1.0)
    f["cv6"] = (f["msg_6h"] + 0.25) / (f["reach_6h"] + 10.0)
    f["engaged"] = (f["deep_views"] + 1.0) / (f["views"] + 4.0)
    f["back_rate"] = (f["revisits"] + 0.5) / (f["users"] + 6.0)
    f["co_msg_norm"] = f["cf_msg"] / (0.01 + f["weighted"])
    f["cf_norm_degree"] = f["affinity"] / (1.0 + f["users"]) ** 0.5
    x = np.empty((len(i), len(f)), dtype=FLOAT, order="F")
    for j, v in enumerate(f.values()):
        x[:, j] = v
    return x, list(f)


def generate(d, day, q, temp, threads, batch=4500):
    cut = -day * DAY
    fn = kernel(temp)
    p, top, hot = stats.load(d, day, temp)
    loc = locations(d, hot)
    for start in range(0, len(q["a"]), batch):
        chunk = {k: v[start : start + batch] for k, v in q.items()}
        h = personal(d, cut, chunk)
        r, i, gr = expand(d, cut, chunk, h, p, top, hot, loc, fn, threads)
        x, names = design(d, cut, chunk, h, p, r, i, gr)
        yield start, ptr(r, len(chunk["a"])), i, x, names
