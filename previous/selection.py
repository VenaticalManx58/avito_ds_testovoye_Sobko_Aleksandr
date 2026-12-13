"""Model selection uses only the development cut two days before test."""

import argparse
import json
from pathlib import Path
import numpy as np
from samples import log, write_record
import neural

MODELS = ["logloss", "net", "lambda", "yeti", "softmax"]
DISC = 1.0 / np.log2(np.arange(2, 12))
IDEAL = np.r_[0.0, DISC.cumsum()]


def rows(ptr):
    return np.repeat(np.arange(len(ptr) - 1, dtype=np.int32), np.diff(ptr))


def topk(ptr, items, scores, k):
    assert np.isfinite(scores).all()
    r = rows(ptr)
    # Dense item ordering in a group is the original signed item order.
    order = np.lexsort((items, -scores, r))
    rank = np.arange(len(order), dtype=np.int32) - ptr[r[order]]
    b = np.r_[0, np.minimum(k, np.diff(ptr)).cumsum()]
    return order[rank < k], b


def quality(y, ptr, den):
    assert (np.diff(ptr) <= 100).all()
    r = rows(ptr)
    z = np.flatnonzero(y)
    hits = np.bincount(r[z], minlength=len(den))
    rank = z - ptr[r[z]]
    top = rank < 10
    dcg = np.bincount(r[z[top]], weights=DISC[rank[top]], minlength=len(den))
    ndcg = dcg / IDEAL[np.clip(den, 1, 10)]
    recall = hits / np.maximum(den, 1)
    assert np.all(hits <= den)
    return ndcg, recall


class Scorer:
    def __init__(self, src, threads):
        self.src, self.threads = src, threads
        self.cache = {}

    def predict(self, key, x, ptr, names):
        if not len(x):
            return np.empty(0)
        if key == "net":
            return neural.score(x, ptr, names, self.src, self.threads)
        if key == "lambda":
            import lightgbm as lgb

            if key not in self.cache:
                self.cache[key] = lgb.Booster(model_file=str(self.src / "lambda.txt"))
            booster = self.cache[key]
            assert booster.feature_name() == names
            return booster.predict(x, raw_score=True, num_threads=self.threads)
        if key not in self.cache:
            import catboost as cb

            self.cache[key] = cb.CatBoost().load_model(str(self.src / (key + ".cbm")))
        m = self.cache[key]
        assert m.feature_names_ == names
        return m.predict(x, prediction_type="RawFormulaVal", thread_count=self.threads)


def shortlist(scorer, selector, x, ptr, i, names):
    score = scorer.predict(selector, x, ptr, names)
    j, b = topk(ptr, i, score, 100)
    return j, b, score[j]


def select_stage(scorer, file, out, final=True):
    with np.load(file) as data:
        x = np.asfortranarray(data["x"])
        y = data["y"]
        ptr = np.r_[0, data["counts"].cumsum()]
        den = data["den"]
        names = data["names"].tolist()
        items = data["items"]
    info = json.loads(file.with_suffix(".json").read_text())
    # Pointwise and listwise retrieval. No training on this day.
    retrieval = {}
    for mode in ["logloss", "net"]:
        j, b, _ = shortlist(scorer, mode, x, ptr, items, names)
        nd, re = quality(y[j], b, den)
        retrieval[mode] = dict(
            recall100=float(re.mean()), found=int(y[j].sum()), ndcg10=float(nd.mean())
        )
    chosen = max(retrieval, key=lambda z: retrieval[z]["recall100"])
    log("Retrieval", retrieval, "selected", chosen)
    write_record(dict(selector=chosen, scores=retrieval), out / "retrieval.json")
    if not final:
        return
    j, b, pre = shortlist(scorer, chosen, x, ptr, items, names)
    z = np.asfortranarray(x[j])
    scores = {}
    for mode in MODELS:
        if mode == chosen and mode != "net":
            scores[mode] = pre
        else:
            scores[mode] = scorer.predict(mode, z, b, names)
    # Fix scales using a single number per ranker, independent of validation data.
    scale = {key: float(np.std(v)) for key, v in scores.items()}
    mixes = {k: [k] for k in MODELS}
    mixes.update(
        point_neural=["logloss", "net"],
        trees=["logloss", "softmax", "lambda", "yeti"],
        listwise=["softmax", "net", "yeti"],
        boost_neural=["logloss", "net", "softmax"],
        all_models=MODELS,
    )
    single = {}
    for key, modes in mixes.items():
        s = sum(scores[m] / scale[m] for m in modes)
        ix, bb = topk(b, items[j], s, 100)
        nd, _ = quality(y[j][ix], bb, den)
        single[key] = float(nd.mean())
    chosen_ranker = max(single, key=single.get)
    selection = dict(
        selector=chosen,
        ranker=chosen_ranker,
        models=mixes[chosen_ranker],
        scale=scale,
        development_day=2,
    )
    write_record(selection, out / "selection.json")
    report = dict(
        data=info,
        retrievers=retrieval,
        rankers_ndcg10=single,
        combinations=mixes,
        selection=selection,
    )
    write_record(report, out / "development.json")
    log("Dev NDCG", single, "selected", chosen_ranker)


def final_scores(scorer, sel, x, b, names, pre):
    y = 0.0
    for model in sel["models"]:
        if model == sel["selector"] and model != "net":
            value = pre
        else:
            value = scorer.predict(model, x, b, names)
        y = y + value / sel["scale"][model]
    return y


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--temp", type=Path, default=Path("work/v2"))
    a.add_argument("--out", type=Path, default=Path("outputs/v2"))
    a.add_argument("--threads", type=int, default=8)
    a.add_argument("--first-only", action="store_true")
    args = a.parse_args()
    select_stage(
        Scorer(args.out, args.threads), args.temp / "lists2.npz", args.out, not args.first_only
    )
