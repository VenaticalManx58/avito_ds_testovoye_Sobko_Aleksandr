"""двухэтапная система рекомендаций с временной валидацией; запуск через launch.sh."""

import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "3")
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from index_data import DAY, log, Index
from samples import samples, DAYS, write_record
from fit import MODES, fit
from selection import Scorer, select, infer, topk, rows, quality, load_config
from pool import generate, kernel, stats
from recommend import targets, lookup
from verify import verify


def config(src):
    return load_config(src)


def ranked(d, day, q, temp, src, threads, batch):
    scorer = Scorer(src, threads)
    selection = config(src)
    for start, ptr, i, x, names in generate(d, day, q, temp, threads, batch=batch):
        item, b, s = infer(scorer, selection, x, ptr, i, names)
        j, p = topk(b, item, s, 100)
        yield start, p, item[j]


def block(args):
    cache, temp, src, threads, cat, start, end, q, truth, den, batch = args
    d = Index(cache)
    d.path = cache
    d.cat = cat
    nd = np.zeros(len(den))
    rec = np.zeros(len(den))
    hit100 = hit10 = done = 0
    for off, b, i in ranked(d, 1, q, temp, src, threads, batch):
        stop = off + len(b) - 1
        # метки присоединяем только после ранжирования, по исходному номеру запроса.
        r = rows(b)
        key = (start + off + r.astype(np.int64)) * d.n + i
        y = lookup(truth, key) < len(truth)
        nd[off:stop], rec[off:stop] = quality(y, b, den[off:stop])
        hit100 += int(y.sum())
        hit10 += int(y[(np.arange(len(r)) - b[r]) < 10].sum())
        done += stop - off
        if off % (batch * 8) == 0:
            log("Holdout, block at", start, "processed", done, "/", end - start)
    assert done == end - start
    return nd, rec, hit100, hit10


def evaluate(d, temp, src, out, threads, jobs=2):
    q, n = d.historical(-DAY, None, 2028)
    truth, den = targets(d, -DAY, q)
    assert n == len(den)
    log("Final cut. All queries", n)
    stats.build(d, 1, temp)
    kernel(temp)
    batch = 2100
    bounds = np.linspace(0, n, jobs + 1, dtype=int)
    args = [
        (
            d.path,
            temp,
            src,
            max(1, threads // jobs),
            d.cat,
            int(lo),
            int(hi),
            {k: v[lo:hi] for k, v in q.items()},
            truth,
            den[lo:hi],
            batch,
        )
        for lo, hi in zip(bounds[:-1], bounds[1:])
    ]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as exe:
            parts = list(exe.map(block, args))
    else:
        parts = [block(args[0])]
    nd = np.concatenate([p[0] for p in parts])
    rec = np.concatenate([p[1] for p in parts])
    pos = den > 0
    assert (nd[~pos] == 0).all() and (rec[~pos] == 0).all()
    result = dict(
        cut_us=-DAY,
        label_end_exclusive_us=0,
        queries=n,
        buyers=len(np.unique(q["user"])),
        empty=int((~pos).sum()),
        positive=int(pos.sum()),
        relevant=len(truth),
        retrieved=sum(p[2] for p in parts),
        top10_hits=sum(p[3] for p in parts),
        positive_query_mean=dict(ndcg10=float(nd[pos].mean()), recall100=float(rec[pos].mean())),
        all_queries_zero_for_empty=dict(ndcg10=float(nd.mean()), recall100=float(rec.mean())),
    )
    log("Validation", result)
    np.savez(temp / "heldout_metrics.npz", ndcg=nd, recall=rec, size=den, user=q["user"])
    write_record(result, out / "reports" / "validation.json")


def predict(d, data, temp, src, out, threads):
    q = d.test(data)
    path = out / "answer.csv"
    with path.open("w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(["request_id", "item_ids"])
        for start, b, i in ranked(d, 0, q, temp, src, threads, 2100):
            ids = d.item_id[i].tolist()
            for rid, left, right in zip(q["request"][start:], b[:-1], b[1:]):
                w.writerow([rid, " ".join(map(str, ids[left : min(left + 10, right)]))])
            log("Test", start + len(b) - 1)
    report = verify(data, path)
    log("Verified", report)
    write_record(report, out / "reports" / "verification.json")


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--cache", type=Path, default=Path("work/index"))
    a.add_argument("--temp", type=Path, default=Path("work/cache"))
    a.add_argument("--out", type=Path, default=Path("results"))
    a.add_argument("--src", type=Path, default=Path(__file__).resolve().parents[1] / "models")
    a.add_argument("--threads", type=int, default=8)
    a.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    a.add_argument("--mode", choices=["all", "predict", "check", "evaluate"], default="predict")
    args = a.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.temp.mkdir(parents=True, exist_ok=True)
    out, src, temp, threads = args.out, args.src, args.temp, args.threads
    if not 1 <= threads <= 128:
        a.error("Set --threads between 1 and 128")
    d = stats.init(args.data, args.cache, threads)
    if args.mode != "predict" and (
        d.t.min() > -max(DAYS) * DAY - DAY // 4 or d.t.max() < -1_000_000
    ):
        a.error("Incomplete history for required temporal cuts")
    if args.mode == "all":
        src = out
        records = [samples(d, day, temp, threads) for day in (*DAYS, 2)]
        write_record(records, out / "reports" / "training.json")
        for mode in MODES:
            fit(mode, temp, out, 5)
        select(Scorer(src, threads), temp, out)
    if args.mode in ("all", "check", "evaluate"):
        evaluate(d, temp, src, out, threads, args.jobs)
    if args.mode != "evaluate":
        predict(d, args.data, temp, src, out, threads)


if __name__ == "__main__":
    main()
