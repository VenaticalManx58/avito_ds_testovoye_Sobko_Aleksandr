"""счётчики и сортировки на временном срезе; кэш можно пересоздать."""

import argparse
from pathlib import Path
import numpy as np
from index_data import Index, DAY, log, prepare
from recommend import popularity


def build(d, day, folder):
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"pop{day}.npz"
    stamp = (d.path / "ready.json").read_text()
    if (
        file.exists()
        and file.with_suffix(".json").exists()
        and file.with_suffix(".json").read_text() == stamp
    ):
        return file
    log("Building statistics", day)
    p, top = popularity(d, -DAY * day)
    # тренд учитывает свежую активность и сглаженную частоту сообщений.
    day_v = p["views_1d"].astype(float)
    recent = day_v + 2 * p["fav_1d"] + 10 * p["msg_1d"] + 1.5 * p["events_6h"]
    rate = (p["msg_3d"] + 0.4) / (p["views_3d"] + 15)
    hot = (
        (recent + 0.04 * p["pop"]) ** 0.6
        * rate**0.68
        * np.exp2(-np.minimum(120, p["latest_h"]) / 36)
    )
    p["heat"] = hot.astype("float32")
    htop = np.empty(d.n, "int32")
    hrank = np.empty_like(htop)
    for left, right in zip(d.gs[:-1], d.gs[1:]):
        order = np.argsort(-p["heat"][left:right], kind="stable")
        htop[left:right] = order + left
        hrank[order + left] = np.arange(1, right - left + 1)
    p["heat_rank"] = hrank
    # для хранения оставляем только объявления с событиями.
    idx = np.flatnonzero(p["users"]).astype("int32")
    keep = {k: v[idx] for k, v in p.items() if k not in ["pop_rank", "heat_rank"]}
    np.savez(file, idx=idx, top=top, htop=htop, **keep)
    file.with_suffix(".json").write_text(stamp)
    log("Saved", file)


def load(d, day, folder):
    build(d, day, folder)
    with np.load(folder / f"pop{day}.npz") as raw:
        idx = raw["idx"]
        top, htop = raw["top"], raw["htop"]
        p = {}
        for k in raw.files:
            if k in ["idx", "top", "htop"]:
                continue
            v = raw[k]
            p[k] = np.full(d.n, 9999 if k.endswith("_h") else 0, dtype=v.dtype)
            p[k][idx] = v
    rank = np.arange(1, d.n + 1, dtype="int32") - d.gs[d.g].astype("int32")
    for key, order in [("pop_rank", top), ("heat_rank", htop)]:
        p[key] = np.empty_like(rank)
        p[key][order] = rank
    return p, top, htop


def init(data, cache, threads=8):
    prepare(data, cache, threads)
    d = Index(cache)
    import duckdb

    with duckdb.connect(config={"threads": threads}) as db:
        db.read_parquet(str(data / "catalog.parquet")).create_view("c")
        d.cat = db.execute("""SELECT microcat_id FROM c WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL
                              GROUP BY microcat_id,region_id ORDER BY microcat_id,region_id""").fetchnumpy()[
            "microcat_id"
        ]
    assert len(d.cat) == len(d.gs) - 1
    d.path = cache
    return d


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--cache", type=Path, default=Path("work/index"))
    a.add_argument("--temp", type=Path, default=Path("work/cache"))
    args = a.parse_args()
    d = init(args.data, args.cache)
    for day in [2, *range(14, 2, -1), 0, 1]:
        build(d, day, args.temp)
