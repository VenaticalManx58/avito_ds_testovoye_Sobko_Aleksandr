"""Paired percentile bootstrap by buyer, for the fixed v3 minus v2 comparison.

The estimand is the macro mean across queries with a nonempty target set. In
each draw a sampled buyer contributes all of their eligible queries, so the
denominator is the number of resampled queries, not the number of buyers.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def bootstrap(buyers, delta, seed, repeats):
    """Two metric columns share the same bootstrap draws."""
    users, inverse, count = np.unique(buyers, return_inverse=True, return_counts=True)
    total = np.column_stack([np.bincount(inverse, weights=column) for column in delta.T])
    rng = np.random.default_rng(seed)
    estimates = np.empty((repeats, delta.shape[1]), dtype=np.float64)
    for k in range(repeats):
        sample = rng.integers(len(users), size=len(users))
        weights = np.bincount(sample, minlength=len(users))
        estimates[k] = (total * weights[:, None]).sum(axis=0) / np.dot(count, weights)
    return np.quantile(estimates, [0.025, 0.975], axis=0, method="linear").T


def compare(old_file, new_file, seed=2027, repeats=2000):
    keys = ("ndcg", "recall")
    with np.load(old_file, allow_pickle=False) as old, np.load(new_file, allow_pickle=False) as new:
        size, users = old["size"], new["user"]
        np.testing.assert_array_equal(size, new["size"])
        if "user" in old:
            np.testing.assert_array_equal(users, old["user"])
        mask = size > 0
        n = len(size)
        assert size.shape == users.shape == (n,) and mask.any()
        assert np.all(size >= 0)
        pair = []
        for source in old, new:
            full = np.column_stack([source[key] for key in keys])
            assert full.shape == (n, 2) and np.isfinite(full).all()
            assert np.all(full[~mask] == 0) and np.all((full >= 0) & (full <= 1 + 1e-10))
            pair.append(full[mask].astype(np.float64, copy=False))
    delta = pair[1] - pair[0]
    intervals = bootstrap(users[mask], delta, seed, repeats)
    report = {
        "method": "Paired buyer-cluster bootstrap, percentile 95% CI",
        "estimand": "v3 minus v2, macro over queries with at least one eligible target",
        "seed": seed,
        "repeats": repeats,
        "queries": n,
        "positive": int(mask.sum()),
        "empty": int((~mask).sum()),
        "positive_buyers": len(np.unique(users[mask])),
    }
    for j, name in enumerate(("ndcg10", "recall100")):
        a, b = [float(x[:, j].mean()) for x in pair]
        report[name] = dict(
            v2=a,
            v3=b,
            change=b - a,
            ci95=intervals[j].tolist(),
            relative_change=(b - a) / a if a else None,
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old", type=Path, default=Path("work/v2/heldout_metrics.npz"))
    p.add_argument("--new", type=Path, default=Path("work/v3/heldout_metrics.npz"))
    p.add_argument("--report", type=Path)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--repeats", type=int, default=2000)
    args = p.parse_args()
    text = json.dumps(compare(args.old, args.new, args.seed, args.repeats), indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
