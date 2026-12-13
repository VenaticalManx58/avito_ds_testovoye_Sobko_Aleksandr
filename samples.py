"""Form training lists for ranking and a time-separated development set."""

from pathlib import Path
import argparse
import json
import numpy as np
from index_data import DAY, log
from recommend import targets, lookup
from pool import generate, stats

DAYS = tuple(range(14, 2, -1))


def write_record(value, file):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def samples(d, day, temp, threads):
    cut = -DAY * day
    training = day >= 3
    q, total = d.historical(cut, None if training else 120000, 2027 + day)
    truth, size = targets(d, cut, q)
    info = dict(
        day=day,
        available=total,
        queries=len(size),
        positives=int((size > 0).sum()),
        empty=int((size == 0).sum()),
        targets=int(size.sum()),
    )
    log("Preparing", info)
    if training:
        # A constant-label list has zero pairwise gradient. During supervised
        # training, lazily materialize only lists that could contain a pair.
        q = {k: v[size > 0] for k, v in q.items()}
        truth, size = targets(d, cut, q)
    xx, yy, counts, items = [], [], [], []
    for start, b, i, x, names in generate(d, day, q, temp, threads):
        row = np.repeat(np.arange(start, start + len(b) - 1), np.diff(b))
        y = lookup(truth, row * d.n + i) < len(truth)
        if training:
            useful = np.bincount(row[y] - start, minlength=len(b) - 1) > 0
        else:
            # Generate every development query first. Empty targets contribute
            # zero under any model and do not need to be retained on disk.
            useful = size[start : start + len(b) - 1] > 0
        keep = useful[row - start]
        xx.append(x[keep])
        yy.append(y[keep])
        items.append(i[keep])
        counts.append(np.diff(b)[useful])
        if start % 22500 == 0:
            log(day, "pool queries", start + len(b) - 1)
    info.update(
        rows=sum(map(len, yy)), lists=sum(map(len, counts)), found=int(sum(y.sum() for y in yy))
    )
    log("Generated", info)
    np.savez(
        temp / f"lists{day}.npz",
        x=np.concatenate(xx),
        y=np.concatenate(yy).astype("uint8"),
        items=np.concatenate(items),
        counts=np.concatenate(counts),
        names=np.asarray(names),
        den=size[size > 0] if not training else [],
    )
    write_record(info, temp / f"lists{day}.json")
    return info


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--cache", type=Path, default=Path("work/index"))
    a.add_argument("--temp", type=Path, default=Path("work/cache"))
    a.add_argument("--threads", type=int, default=8)
    args = a.parse_args()
    d = stats.init(args.data, args.cache, args.threads)
    for day in (*DAYS, 2):
        samples(d, day, args.temp, args.threads)
