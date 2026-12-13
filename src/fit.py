"""обучение моделей на целых группах запросов с разделением по времени."""

from pathlib import Path
import numpy as np
from samples import DAYS, log
import argparse
import json
import gc

MODES = ["deep", "mlp", "xendcg", "yeti"]


def matrix(temp, mode):
    reports = [json.loads((temp / f"lists{day}.json").read_text()) for day in DAYS]
    total = sum(doc["rows"] for doc in reports)
    chance = {"mlp": 0.255, "xendcg": 0.145, "yeti": 0.084, "deep": 1.0}[mode]
    seed = {"mlp": 881, "xendcg": 830, "yeti": 181, "deep": 1}[mode]
    limit = min(total, int(total * chance) + sum(doc["found"] for doc in reports) + 20000)
    rng = np.random.default_rng(seed)
    xx = None
    sizes, yy = [], []
    offset = 0
    for day in DAYS:
        with np.load(temp / f"lists{day}.npz") as raw:
            if xx is None:
                names = raw["names"].tolist()
                xx = np.empty((limit, len(names)), np.float32)
            assert raw["names"].tolist() == names
            y = raw["y"]
            arr = raw["x"]
            b = raw["counts"]
            if chance < 1:
                keep = (y > 0) | (rng.random(len(y)) < chance)
                b = np.add.reduceat(keep, np.r_[0, b.cumsum()[:-1]])
                y = y[keep]
                arr = arr[keep]
            xx[offset : offset + len(y)] = arr
            offset += len(y)
            yy.append(y)
            sizes.append(b)
            del arr
    y = np.concatenate(yy)
    ptr = np.r_[0, np.concatenate(sizes).cumsum()]
    assert len(y) == ptr[-1] == offset
    log(
        "Training",
        mode,
        offset,
        "rows",
        len(names),
        "features",
        len(ptr) - 1,
        "lists",
        int(y.sum()),
        "hits",
    )
    return xx[:offset], y, ptr, names


def fit(mode, temp, out, threads):
    out.mkdir(exist_ok=True, parents=True)
    x, y, b, names = matrix(temp, mode)
    if mode == "deep":
        import deep

        deep.fit(x, y, b, names, out, threads)
    if mode == "mlp":
        import neural

        neural.fit(x, y, b, names, out, threads)
    if mode == "xendcg":
        import lightgbm as lgb

        params = dict(
            objective="rank_xendcg",
            metric="ndcg",
            ndcg_eval_at=[10],
            learning_rate=0.073,
            num_leaves=35,
            min_data_in_leaf=125,
            feature_fraction=0.73,
            lambda_l2=2.0,
            num_threads=threads,
            deterministic=True,
            force_col_wise=True,
            seed=178,
            max_bin=100,
            verbosity=-1,
        )
        ds = lgb.Dataset(x, label=y, group=np.diff(b), feature_name=names)
        model = lgb.train(params, ds, num_boost_round=230)
        model.save_model(str(out / "xendcg.txt"))
    if mode == "yeti":
        import catboost as cb

        model = cb.CatBoostRanker(
            iterations=210,
            depth=7,
            learning_rate=0.10,
            thread_count=threads,
            loss_function="YetiRank:permutations=5",
            l2_leaf_reg=4,
            random_seed=321,
            border_count=114,
            allow_writing_files=False,
            verbose=50,
        )
        group = np.repeat(np.arange(len(b) - 1), np.diff(b))
        pool = cb.Pool(
            np.asfortranarray(x), label=y, group_id=group, feature_names=names, thread_count=threads
        )
        del x
        gc.collect()
        model.fit(pool)
        model.save_model(str(out / "yeti.cbm"))
    log("Saved", mode)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--temp", type=Path, default=Path("work/cache"))
    a.add_argument("--out", type=Path, default=Path("outputs/model"))
    a.add_argument("--threads", type=int, default=6)
    a.add_argument("modes", nargs="+", choices=MODES)
    args = a.parse_args()
    for m in args.modes:
        fit(m, args.temp, args.out, args.threads)
