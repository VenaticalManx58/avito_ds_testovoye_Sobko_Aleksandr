"""целочисленные индексы событий; статистики и метки здесь не сохраняются."""

from pathlib import Path
import argparse
import json
import time

import duckdb
import numpy as np

US = 1_000_000
H = 3600 * US
DAY = 24 * H
VIEW, FAV, MSG = 0, 1, 2


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def starts(keys):
    """первая позиция каждого непрерывного участка одинаковых ключей."""
    return np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1] if len(keys) else np.empty(0, int)


def prepare(data, cache, threads=8):
    cache.mkdir(parents=True, exist_ok=True)
    metadata = {
        p.name: [p.stat().st_size, p.stat().st_mtime_ns]
        for p in (data / "catalog.parquet", data / "history.parquet")
    }
    metadata["schema_version"] = 2
    stamp = cache / "ready.json"
    if stamp.exists() and json.loads(stamp.read_text()) == metadata:
        return
    stamp.unlink(missing_ok=True)
    db = duckdb.connect(
        config={"threads": threads, "memory_limit": "12GB", "temp_directory": str(cache / "tmp")}
    )
    for name in ["catalog", "history"]:
        db.read_parquet(str(data / (name + ".parquet"))).create_view(name)
    log("Indexing eligible catalog")
    db.execute("""
        CREATE TEMP TABLE cat AS
        SELECT item_id, location_id,
               (dense_rank() OVER (ORDER BY microcat_id, region_id) - 1)::INTEGER AS g,
               (row_number() OVER (ORDER BY microcat_id, region_id, item_id) - 1)::INTEGER AS i
        FROM catalog WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL
    """)
    assert db.execute("select count(*)=count(distinct item_id) from cat").fetchone()[0]
    c = db.execute("select item_id,location_id,g from cat order by i").fetchnumpy()
    for col, a in c.items():
        assert not np.ma.is_masked(a), col
        np.save(cache / col, a)
    n = len(c["g"])
    # коды пар «покупатель — группа» и «запрос — объявление» помещаются в int64.
    assert n < 2**31 and c["g"][-1] < 2**30
    del c
    log("Ordering events by buyer, catalog group and time")
    ev = db.execute("""
        SELECT h.user_id AS u, c.g AS eg, c.i AS i, h.event_time_offset_us AS t,
          CASE h.event_type WHEN 'view' THEN 0 WHEN 'favorite' THEN 1
                            WHEN 'first_text_message' THEN 2 END::UTINYINT AS k
        FROM history h JOIN cat c USING (item_id)
        ORDER BY u, eg, t, i, k
    """).fetchnumpy()
    db.close()
    assert not any(np.ma.is_masked(x) for x in ev.values())
    assert len(ev["i"]) < 2**31
    # одинаковые покупатель, объявление, действие и время дают одно событие.
    # повторы первого сообщения не создают новую цель, в том числе после отсечения.
    same = np.ones(max(0, len(ev["t"]) - 1), bool)
    for col in ["u", "i", "t", "k"]:
        same &= ev[col][1:] == ev[col][:-1]
    keep = np.r_[True, ~same][: len(ev["t"])]
    m = np.flatnonzero(ev["k"] == MSG)
    key = ev["u"][m].astype(np.int64) * n + ev["i"][m]
    keep[m] = False
    keep[m[np.unique(key, return_index=True)[1]]] = True
    ev = {col: arr[keep] for col, arr in ev.items()}
    for name in ["u", "eg", "i", "t", "k"]:
        np.save(cache / name, ev[name])
    log("Inverting", len(ev["i"]), "events")
    # обратный индекс содержит и будущие события; порядок внутри объявления устойчивый.
    # при расчёте признаков всегда оставляем только события до отсечения.
    idx = np.argsort(ev["i"], kind="stable").astype("int32")
    np.save(cache / "idx", idx)
    np.save(cache / "ptr", np.r_[0, np.bincount(ev["i"], minlength=n).cumsum()].astype("int32"))
    stamp.write_text(json.dumps(metadata))
    log("Index ready")


def ug(user, group):
    return user.astype(np.int64) * (1 << 30) + group


def span(left, right):
    """разворачиваем интервалы [left_j, right_j) в номера строк и позиций без декартова соединения."""
    cnt = right.astype(np.int64) - left
    row = np.repeat(np.arange(len(cnt), dtype=np.int32), cnt)
    pos = np.arange(len(row), dtype=np.int32) + (right - cnt.cumsum()).astype(np.int32)[row]
    return row, pos


class Index:
    def __init__(self, path):
        for name in "item_id location_id g u eg i t k idx ptr".split():
            setattr(self, name, np.load(path / (name + ".npy"), mmap_mode="r"))
        self.n = len(self.g)
        self.gs = np.r_[starts(self.g), self.n]
        self.us = np.r_[
            0,
            np.flatnonzero((self.u[1:] != self.u[:-1]) | (self.eg[1:] != self.eg[:-1])) + 1,
            len(self.u),
        ].astype("int32")
        if not len(self.u):
            self.us = np.array([0], dtype=np.int32)
        self.uk = ug(self.u[self.us[:-1]], self.eg[self.us[:-1]])
        self.ugid = np.repeat(np.arange(len(self.uk), dtype=np.int32), np.diff(self.us))

    def test(self, data, requests="requests.parquet"):
        with duckdb.connect(config={"threads": 4}) as db:
            x = db.read_parquet(str(data / requests)).fetchnumpy()
        lookup = np.argsort(self.item_id, kind="stable")
        a = lookup[np.searchsorted(self.item_id[lookup], x["anchor_item_id"])].astype("int32")
        assert np.array_equal(self.item_id[a], x["anchor_item_id"])
        assert (x["anchor_view_offset_us"] < 0).all()
        return dict(a=a, user=x["user_id"], at=x["anchor_view_offset_us"], request=x["request_id"])

    def historical(self, cut, limit, seed):
        # берём только прошлые просмотры; при равном времени выбираем меньший item_id.
        pos = np.flatnonzero((self.k == VIEW) & (self.t >= cut - 6 * H) & (self.t < cut))
        pos = pos[np.lexsort((self.i[pos], -self.t[pos], self.ugid[pos]))]
        pos = pos[starts(self.ugid[pos])]
        total = len(pos)
        if limit and limit < total:
            pos = np.random.default_rng(seed).choice(pos, size=limit, replace=False)
        return dict(a=self.i[pos], user=self.u[pos], at=self.t[pos]), total


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    prepare(args.data, args.cache, args.threads)
