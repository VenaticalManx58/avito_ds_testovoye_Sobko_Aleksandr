"""Popularity baseline. Preserves query order and does not consult the labels to rank."""

from pathlib import Path
import argparse
import csv
import numpy as np
from index_data import DAY
from recommend import lookup, personal, targets
from samples import write_record
from selection import quality, rows
import stats
from verify import verify


def popular(d, q, cut, order, k):
    n = len(q["a"])
    g = d.g[q["a"]]
    h = personal(d, cut, q)
    bans = h["key"][h["blocked"] > 0]
    # The first k+1+banned items always contain enough eligible recommendations.
    count = np.bincount(bans // d.n, minlength=n)
    sizes = np.minimum(k + 1 + count, np.diff(d.gs)[g])
    ptr = np.r_[0, sizes.cumsum()]
    r = rows(ptr)
    items = order[d.gs[g[r]] + (np.arange(len(r)) - ptr[r])]
    eligible = (items != q["a"][r]) & (lookup(bans, r.astype("int64") * d.n + items) == len(bans))
    idx = np.flatnonzero(eligible)
    r = r[idx]
    b = np.r_[0, np.bincount(r, minlength=n).cumsum()]
    take = (np.arange(len(r)) - b[r]) < k
    return items[idx[take]], np.r_[0, np.minimum(k, np.diff(b)).cumsum()]


def batches(d, q, day, temp, k):
    with np.load(stats.build(d, day, temp)) as raw:
        order = raw["top"]
    for start in range(0, len(q["a"]), 15000):
        ch = {key: value[start : start + 15000] for key, value in q.items()}
        i, b = popular(d, ch, -day * DAY, order, k)
        yield start, i, b


def evaluate(d, temp):
    q, n = d.historical(-DAY, None, 2028)
    truth, den = targets(d, -DAY, q)
    nd, rec = np.zeros(n), np.zeros(n)
    for start, i, b in batches(d, q, 1, temp, 100):
        end = start + len(b) - 1
        key = (rows(b).astype("int64") + start) * d.n + i
        nd[start:end], rec[start:end] = quality(lookup(truth, key) < len(truth), b, den[start:end])
    pos = den > 0
    return dict(
        queries=n,
        positive=int(pos.sum()),
        empty=int((~pos).sum()),
        relevant=len(truth),
        positive_query_mean=dict(ndcg10=float(nd[pos].mean()), recall100=float(rec[pos].mean())),
        all_queries_zero_for_empty=dict(ndcg10=float(nd.mean()), recall100=float(rec.mean())),
    )


def predict(d, data, temp, answer):
    q = d.test(data)
    with answer.open("w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(["request_id", "item_ids"])
        for start, i, b in batches(d, q, 0, temp, 10):
            ids = d.item_id[i].tolist()
            for rid, lo, hi in zip(q["request"][start:], b[:-1], b[1:]):
                w.writerow([rid, " ".join(map(str, ids[lo:hi]))])
    return verify(data, answer)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("work/index"))
    p.add_argument("--temp", type=Path, default=Path("work/v3"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--predict", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = stats.init(args.data, args.cache)
    if args.predict:
        report = predict(d, args.data, args.temp, args.out / "popularity.csv")
        write_record(report, args.out / "popularity_check.json")
    else:
        report = evaluate(d, args.temp)
        write_record(report, args.out / "popularity.json")
    print(report)
