"""Predict requests_extra.parquet with the saved V3 ensemble, without training."""

import argparse
import csv
import json
from pathlib import Path

import stats
from run import ranked
from verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("work/index"))
    parser.add_argument("--temp", type=Path, default=Path("work/v3"))
    parser.add_argument("--src", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, default=Path("extra_results"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.temp.mkdir(parents=True, exist_ok=True)
    data = stats.init(args.data, args.cache, args.threads)
    queries = data.test(args.data, "requests_extra.parquet")
    answer = args.out / "answer_extra.csv"
    pending = args.out / "answer_extra.partial.csv"
    expected = len(queries["request"])
    processed = 0
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["request_id", "item_ids"])
        for start, bounds, items in ranked(
            data, 0, queries, args.temp, args.src, args.threads, 2100
        ):
            assert start == processed
            ids = data.item_id[items].tolist()
            for request, left, right in zip(
                queries["request"][start:], bounds[:-1], bounds[1:]
            ):
                writer.writerow([request, " ".join(map(str, ids[left : min(left + 10, right)]))])
                processed += 1
            stream.flush()
            print(f"Extra: {processed}/{expected}", flush=True)
    assert processed == expected
    report = verify(args.data, pending, requests="requests_extra.parquet")
    pending.replace(answer)
    (args.out / "verification_extra.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(answer.resolve(), flush=True)


if __name__ == "__main__":
    main()
