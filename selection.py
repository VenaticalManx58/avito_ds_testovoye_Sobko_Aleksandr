"""Model selection uses only the development cut two days before test."""

import argparse
import json
from pprint import pformat
import runpy
from pathlib import Path
import numpy as np
from samples import log, write_record
import neural

from fit import MODES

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
        if key == "deep":
            import deep

            return deep.score(x, ptr, names, self.src, self.threads)
        if key == "mlp":
            return neural.score(x, ptr, names, self.src, self.threads)
        if key == "xendcg":
            import lightgbm as lgb

            if key not in self.cache:
                self.cache[key] = lgb.Booster(model_file=str(self.src / "xendcg.txt"))
            booster = self.cache[key]
            assert booster.feature_name() == names
            return booster.predict(x, raw_score=True, num_threads=self.threads)
        if key not in self.cache:
            import catboost as cb

            self.cache[key] = cb.CatBoost().load_model(str(self.src / (key + ".cbm")))
        m = self.cache[key]
        assert m.feature_names_ == names
        return m.predict(x, prediction_type="RawFormulaVal", thread_count=self.threads)


# Compare a fixed registry. No per-cohort weight search on the small development split.
SEARCH = {
    "attention": ["deep"],
    "mlp": ["mlp"],
    "xe": ["xendcg"],
    "yeti": ["yeti"],
    "two_nets": ["deep", "mlp"],
    "hybrid": ["deep", "xendcg"],
    "neural_and_yeti": ["deep", "yeti"],
}
RANK = {
    "retain": ["pre"],
    "attention": ["deep"],
    "mlp": ["mlp"],
    "xe": ["xendcg"],
    "yeti": ["yeti"],
    "neural": ["deep", "mlp"],
    "boosting": ["xendcg", "yeti"],
    "all": ["deep", "mlp", "xendcg", "yeti"],
    "two_stages": ["pre", "deep", "mlp", "xendcg", "yeti"],
    "gated_and_tree": ["deep", "yeti"],
    "with_prior": ["pre", "deep", "xendcg"],
    "with_prior_pairwise": ["pre", "deep", "yeti"],
}


def mix(components, scale, parts):
    return sum(components[k] / scale[k] for k in parts) / len(parts)


def choose(scores, registry, b, item, y, den, metric):
    scale = {key: max(1e-8, float(np.std(value))) for key, value in scores.items()}
    report = {}
    for name, parts in registry.items():
        score = mix(scores, scale, parts)
        j, bb = topk(b, item, score, 100)
        nd, re = quality(y[j], bb, den)
        report[name] = dict(
            ndcg10=float(nd.mean()), recall100=float(re.mean()), found=int(y[j].sum())
        )
    best = max(report, key=lambda key: report[key][metric])
    log(metric, report, "winner", best)
    return dict(name=best, models=registry[best], scale=scale), report


def load_config(src):
    """Load settings from the same folder as weights, without module caching."""
    return runpy.run_path(str(Path(src) / "model_config.py"))["CONFIG"]


def save_config(config, out):
    """Keep a retrained ensemble's settings next to its saved weights."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    source = '"""Ensemble settings for the weights in this folder."""\n\nCONFIG = '
    (out / "model_config.py").write_text(
        source + pformat(config, sort_dicts=False, width=88) + "\n", encoding="utf-8"
    )


def select(scorer, temp, out):
    with np.load(temp / "lists2.npz") as data:
        x = data["x"]
        y = data["y"]
        ptr = np.r_[0, data["counts"].cumsum()]
        den = data["den"]
        names = data["names"].tolist()
        items = data["items"]
    info = json.loads((temp / "lists2.json").read_text())
    assert len(den) == info["positives"] and np.sum(den) == info["targets"]
    raw = {k: scorer.predict(k, x, ptr, names) for k in MODES}
    first, results = choose(raw, SEARCH, ptr, items, y, den, "recall100")
    pre = mix(raw, first["scale"], first["models"])
    j, b = topk(ptr, items, pre, 100)
    z = x[j]
    # Only the list-dependent neural networks change with the new context.
    scores = {
        k: (scorer.predict(k, z, b, names) if k in ["mlp", "deep"] else raw[k][j]) for k in MODES
    }
    scores["pre"] = pre[j]
    second, final = choose(scores, RANK, b, items[j], y[j], den, "ndcg10")
    config = dict(retrieval=first, ranking=second, development_day=2)
    write_record(
        dict(
            data=info,
            shortlist=results,
            ranking=final,
            search_models=SEARCH,
            rerank_models=RANK,
            configuration=config,
        ),
        out / "reports" / "development.json",
    )
    save_config(config, out)
    return config


def infer(scorer, config, x, ptr, items, names):
    f, s = config["retrieval"], config["ranking"]
    raw = {k: scorer.predict(k, x, ptr, names) for k in f["models"]}
    pre = mix(raw, f["scale"], f["models"])
    j, b = topk(ptr, items, pre, 100)
    z = x[j]
    scores = {"pre": pre[j]}
    for k in s["models"]:
        if k == "pre":
            continue
        if k in raw and k not in ("deep", "mlp"):
            scores[k] = raw[k][j]
        else:
            scores[k] = scorer.predict(k, z, b, names)
    return items[j], b, mix(scores, s["scale"], s["models"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--temp", type=Path, default=Path("work/cache"))
    a.add_argument("--out", type=Path, default=Path("outputs/model"))
    a.add_argument("--threads", type=int, default=6)
    args = a.parse_args()
    select(Scorer(args.out, args.threads), args.temp, args.out)
