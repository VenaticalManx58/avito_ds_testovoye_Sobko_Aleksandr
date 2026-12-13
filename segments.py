"""Post-hoc diagnostics. No feature or training code imports this file."""

from pathlib import Path
import argparse
import numpy as np
from index_data import Index, DAY
from recommend import targets, lookup, personal
from samples import write_record


def split(d):
    cut = -DAY
    q, n = d.historical(cut, None, 2028)
    truth, den = targets(d, cut, q)
    row, item = divmod(truth, d.n)
    active = np.zeros(d.n, bool)
    active[d.i[d.t < cut]] = True
    positive = den > 0
    personal_hit = np.zeros(len(truth), bool)
    # This operation is a description of the labels after scoring, not a sub-selection for ranking.
    indices = np.flatnonzero(positive)
    reindex = np.searchsorted(indices, row)
    past = personal(d, cut, {k: v[indices] for k, v in q.items()})
    j = lookup(past["key"], reindex * d.n + item)
    personal_hit[:] = j < len(past["key"])
    assert np.all(active[item[personal_hit]])
    seen = np.bincount(row[personal_hit], minlength=n) > 0
    warm = np.bincount(row[active[item]], minlength=n) > 0
    masks = {
        "at_least_one_personal": seen,
        "no_personal_but_warm": ~seen & warm,
        "only_items_without_past_activity": positive & ~warm,
    }
    np.testing.assert_array_equal(sum(masks.values()), positive.astype(int))
    return q["user"], den, masks


def summarize(cache, old, new):
    user, den, masks = split(Index(cache))
    report = {}
    for key, path in [("v2", old), ("v3", new)]:
        with np.load(path) as vals:
            np.testing.assert_array_equal(vals["size"], den)
            if "user" in vals:
                np.testing.assert_array_equal(vals["user"], user)
            for name, mask in masks.items():
                section = report.setdefault(
                    name, {"queries": int(mask.sum()), "targets": int(den[mask].sum())}
                )
                section[key] = dict(
                    ndcg10=float(vals["ndcg"][mask].mean()),
                    recall100=float(vals["recall"][mask].mean()),
                    retrieved=int(np.rint(vals["recall"][mask] * den[mask]).sum()),
                )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("work/index"))
    p.add_argument("--old", type=Path, default=Path("work/v2/heldout_metrics.npz"))
    p.add_argument("--new", type=Path, default=Path("work/v3/heldout_metrics.npz"))
    p.add_argument("--out", type=Path, default=Path("segments.json"))
    args = p.parse_args()
    report = summarize(args.cache, args.old, args.new)
    write_record(report, args.out)
    print(report)
