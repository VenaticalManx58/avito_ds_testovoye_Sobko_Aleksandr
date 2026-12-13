"""Ranking objectives. All configurations use the same temporal boundaries."""

import gc
import argparse
import json
from pathlib import Path
import numpy as np
from samples import DAYS, log
import neural


def materialize(temp, mode):
    meta = [json.loads((temp / f"lists{day}.json").read_text()) for day in DAYS]
    total = sum(x["rows"] for x in meta)
    x = None
    sizes = []
    yy = []
    start = 0
    rng = np.random.default_rng(2027)
    for day in DAYS:
        with np.load(temp / f"lists{day}.npz") as raw:
            names = raw["names"].tolist()
            if x is None:
                x = np.empty((total, len(names)), np.float32)
            y = raw["y"]
            data = raw["x"]
            counts = raw["counts"]
            if mode == "net":
                take = slice(None)
            else:
                # Selection is independent of candidate position and all covariates.
                chance = {"logloss": 0.27, "softmax": 0.26, "lambda": 0.34, "yeti": 0.12}[mode]
                take = (rng.random(len(y)) < chance) | (y > 0)
                counts = np.add.reduceat(take, np.r_[0, counts.cumsum()[:-1]])
            sizes.append(counts)
            yy.append(y[take])
            n = len(yy[-1])
            x[start : start + n] = data[take]
            start += n
    x.resize((start, len(names)), refcheck=False)
    y = np.concatenate(yy)
    ptr = np.r_[0, np.concatenate(sizes).cumsum()]
    assert len(x) == len(y) == ptr[-1]
    log("Training", mode, x.shape, len(ptr) - 1, "groups", int(y.sum()), "hits")
    return x, y, ptr, names


def fit(mode, temp, out, threads):
    out.mkdir(parents=True, exist_ok=True)
    x, y, b, names = materialize(temp, mode)
    if mode == "net":
        neural.fit(x, y, b, names, out, threads=threads)
    elif mode == "lambda":
        import lightgbm as lgb

        params = dict(
            objective="lambdarank",
            metric="ndcg",
            ndcg_eval_at=[10],
            lambdarank_truncation_level=13,
            learning_rate=0.058,
            num_leaves=28,
            min_data_in_leaf=150,
            feature_fraction=0.78,
            lambda_l2=3.0,
            num_threads=threads,
            deterministic=True,
            force_col_wise=True,
            seed=2027,
            max_bin=127,
            verbosity=-1,
        )
        ds = lgb.Dataset(x, label=y, group=np.diff(b), feature_name=names)
        model = lgb.train(params, ds, num_boost_round=210)
        model.save_model(str(out / "lambda.txt"))
    else:
        import catboost as cb

        common = dict(
            thread_count=threads,
            allow_writing_files=False,
            verbose=50,
            l2_leaf_reg=4,
            random_seed=2027,
            border_count=128,
        )
        if mode == "logloss":
            model = cb.CatBoostClassifier(
                iterations=265, depth=7, learning_rate=0.093, loss_function="Logloss", **common
            )
            groups = None
        else:
            if mode == "softmax":
                model = cb.CatBoostRanker(
                    iterations=240,
                    depth=7,
                    learning_rate=0.11,
                    loss_function="QuerySoftMax",
                    **common,
                )
            else:
                model = cb.CatBoostRanker(
                    iterations=185,
                    depth=6,
                    learning_rate=0.093,
                    loss_function="YetiRank:permutations=5",
                    **common,
                )
            groups = np.repeat(np.arange(len(b) - 1), np.diff(b))
        pool = cb.Pool(
            np.asfortranarray(x),
            label=y,
            group_id=groups,
            feature_names=names,
            thread_count=threads,
        )
        del x
        gc.collect()
        model.fit(pool)
        model.save_model(str(out / (mode + ".cbm")))
    log("Saved", mode)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--temp", type=Path, default=Path("work/v2"))
    a.add_argument("--out", type=Path, default=Path("outputs/v2"))
    a.add_argument("--threads", type=int, default=8)
    a.add_argument("modes", nargs="+")
    args = a.parse_args()
    for mode in args.modes:
        fit(mode, args.temp, args.out, args.threads)
