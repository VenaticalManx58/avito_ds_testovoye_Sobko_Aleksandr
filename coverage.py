"""Diagnostic counts after model selection. No inputs from here enter inference."""

from pathlib import Path
import argparse
import numpy as np
from index_data import DAY, Index
from recommend import targets, personal, lookup
from samples import write_record


def analyze(cache, day):
    d = Index(cache)
    cut = -DAY * day
    q, _ = d.historical(cut, 120000 if day == 2 else None, 2027 + day)
    truth, den = targets(d, cut, q)
    # This is a label audit, independent of the selected retrieval model.
    row = truth // d.n
    i = truth % d.n
    known = np.zeros(d.n, bool)
    known[d.i[d.t < cut]] = True
    seen = 0
    saved = 0
    for start in range(0, len(den), 30000):
        sub = {key: col[start : start + 30000] for key, col in q.items()}
        h = personal(d, cut, sub)
        select = (row >= start) & (row < start + len(sub["a"]))
        pos = lookup(h["key"], truth[select] - start * d.n)
        pos = pos[pos < len(h["key"])]
        seen += len(pos)
        saved += int((h["saved"][pos] > 0).sum())
    return dict(
        day=day,
        queries=len(den),
        targets=len(truth),
        seen_or_saved_by_buyer=seen,
        saved_by_buyer=saved,
        known_only_from_others=int(known[i].sum()) - seen,
        no_events_before_cut=int((~known[i]).sum()),
        same_location_as_anchor=int(np.sum(d.location_id[q["a"][row]] == d.location_id[i])),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--cache", type=Path, default=Path("work/index"))
    a.add_argument("--out", type=Path, default=Path("coverage.json"))
    args = a.parse_args()
    result = [analyze(args.cache, day) for day in [2, 1]]
    print(result)
    write_record(result, args.out)
