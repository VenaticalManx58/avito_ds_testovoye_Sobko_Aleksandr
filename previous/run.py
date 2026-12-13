"""Reproduce the v2 selection, full last-day evaluation and submission."""

import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "3")
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from index_data import DAY, log
from samples import samples, DAYS, write_record
from models import fit
from selection import MODELS, topk, Scorer, select_stage, final_scores, shortlist, rows, quality
from pool import stats, generate
from recommend import targets, lookup
from verify import verify


def batches(d, day, q, temp, threads, scorer, selector):
    for start, ptr, i, x, names in generate(d, day, q, temp, threads):
        j, b, pre = shortlist(scorer, selector, x, ptr, i, names)
        yield start, b, i[j], np.asfortranarray(x[j]), names, pre


def load_selection(src):
    return json.loads((src / "selection.json").read_text())


def evaluate(d, temp, src, out, threads):
    q, total = d.historical(-DAY, None, 2028)
    n = len(q["a"])
    assert n == total
    log("Final cut. All queries", n)
    scorer = Scorer(src, threads)
    selector = json.loads((src / "retrieval.json").read_text())["selector"]
    sel = load_selection(src)
    assert selector == sel["selector"]
    source = batches(d, 1, q, temp, threads, scorer, selector)
    # Isolate all label lookups from retrieval and ranking. No conditional ranking.
    truth, size = targets(d, -DAY, q)
    ndcg = np.zeros(n)
    recall = np.zeros(n)
    reached = 0
    nhit = 0
    considered = 0
    for start, b, i, x, names, pre in source:
        end = start + len(b) - 1
        s = final_scores(scorer, sel, x, b, names, pre)
        j, rb = topk(b, i, s, 100)
        ids = (start + rows(rb).astype(np.int64)) * d.n + i[j]
        y = lookup(truth, ids) < len(truth)
        reached += int(y.sum())
        nhit += int(y[(np.arange(len(y)) - rb[rows(rb)]) < 10].sum())
        ndcg[start:end], recall[start:end] = quality(y, rb, size[start:end])
        considered += end - start
        if start % 45000 == 0:
            log("Ranked", end, "of", n)
    assert considered == n
    good = size > 0
    assert (ndcg[~good] == 0).all() and (recall[~good] == 0).all()
    report = dict(
        cut_us=-DAY,
        label_end_exclusive_us=0,
        queries=n,
        buyers=len(np.unique(q["user"])),
        empty=int((~good).sum()),
        positive=int(good.sum()),
        relevant=len(truth),
        retrieved=reached,
        top10_hits=nhit,
        positive_query_mean=dict(
            ndcg10=float(ndcg[good].mean()), recall100=float(recall[good].mean())
        ),
        all_queries_zero_for_empty=dict(ndcg10=float(ndcg.mean()), recall100=float(recall.mean())),
    )
    log("Validation", report)
    write_record(report, out / "validation.json")
    np.savez(temp / "heldout_metrics.npz", ndcg=ndcg, recall=recall, size=size)


def predict(d, data, temp, src, out, threads):
    q = d.test(data)
    scorer = Scorer(src, threads)
    sel = load_selection(src)
    path = out / "answer.csv"
    with path.open("w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(["request_id", "item_ids"])
        for start, b, i, x, names, pre in batches(d, 0, q, temp, threads, scorer, sel["selector"]):
            s = final_scores(scorer, sel, x, b, names, pre)
            j, z = topk(b, i, s, 10)
            ids = d.item_id[i[j]].tolist()
            for rid, left, right in zip(q["request"][start:], z[:-1], z[1:]):
                w.writerow([rid, " ".join(map(str, ids[left:right]))])
            log("Test", start + len(z) - 1)
    report = verify(data, path)
    log("Verified", report)
    write_record(report, out / "verification.json")


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--cache", type=Path, default=Path("work/index"))
    a.add_argument("--temp", type=Path, default=Path("work/v2"))
    a.add_argument("--out", type=Path, default=Path("results"))
    a.add_argument("--src", type=Path, default=Path(__file__).parent)
    a.add_argument("--threads", type=int, default=8)
    a.add_argument("--mode", choices=["all", "predict", "check"], default="predict")
    args = a.parse_args()
    if not 1 <= args.threads <= 128:
        a.error("Set --threads between 1 and 128")
    args.out.mkdir(parents=True, exist_ok=True)
    args.temp.mkdir(parents=True, exist_ok=True)
    out, src, temp, threads = args.out, args.src, args.temp, args.threads
    d = stats.init(args.data, args.cache, threads)
    if args.mode in ("all", "check"):
        if d.t.min() > -max(DAYS) * DAY - DAY // 4 or d.t.max() < -1_000_000:
            a.error("Expected complete windows for the 28-day public dataset")
    if args.mode == "all":
        src = out
        records = [samples(d, day, temp, threads) for day in (*DAYS, 2)]
        write_record(records, out / "training.json")
        for mode in MODELS:
            fit(mode, temp, out, threads)
        select_stage(Scorer(src, threads), temp / "lists2.npz", out)
    if args.mode in ("all", "check"):
        evaluate(d, temp, src, out, threads)
    predict(d, args.data, temp, src, out, threads)


if __name__ == "__main__":
    main()
