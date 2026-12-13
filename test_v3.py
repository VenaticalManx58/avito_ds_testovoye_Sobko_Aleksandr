"""Small end-to-end tests, including a clean build of the candidate kernel."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import duckdb
import numpy as np

from index_data import DAY, H, MSG
from recommend import targets
import pool
import stats


DAY_NO = 2
T = -DAY_NO * DAY
A, B, C, D, BLOCKED = -11, 7, 8, 9, 10
V, F, M = "view", "favorite", "first_text_message"
# Event offsets relative to T. Items 29 and 30 are from regions on either side
# of the anchor region in the index. Item 31 belongs to another category.
PAST = [
    (1, B, F, -5 * H),
    (1, C, V, -4 * H),
    (1, A, V, -H),
    (1, BLOCKED, M, -20),
    (1, 101, V, -H),
    (1, 101, M, -4),
    (2, A, V, -4 * H),
    (2, A, V, -3 * H),
    (2, A, V, -3 * H),
    (2, B, V, -2 * H),
    (2, B, M, -H),
    (2, B, M, -H),
    (2, B, M, -100),
    (3, B, M, -3 * H),
    (3, A, V, -2 * H),
    (1, 29, V, -3 * H),
    (1, 30, V, -2 * H),
    (1, 31, V, -2 * H),
    (4, 30, V, -4 * H),
    (4, D, V, -3 * H),
    (4, D, F, -2 * H),
    (5, 29, V, -4 * H),
    (5, D, M, -3 * H),
    (6, 31, V, -4 * H),
    (6, D, V, -3 * H),
    (7, 29, V, -73 * H - 1_000_000),
    (7, D, V, -H),  # one second outside the 72 h pair window
    (8, 29, V, -73 * H),
    (8, D, V, -H),  # exactly at the inclusive boundary
    # Only the second most recent visit to A can retrieve C for buyer 9.
    (9, A, V, -202 * H),  # third visit must be ignored
    (9, D, V, -201 * H),
    (9, A, V, -102 * H),
    (9, C, V, -102 * H + 20_000_000),
    (9, C, V, -102 * H + 40_000_000),
    (9, A, V, -H),
    # Buyer 10 contacted two items (including a seed the query buyer also
    # contacted). More than one shared seed must not inflate buyer counts.
    (10, BLOCKED, M, -4 * H),
    (10, BLOCKED, M, -3 * H),
    (10, B, F, -2 * H),
    (10, C, M, -H),
    (10, C, M, -H),
    # A final eligible view without an observed next event is censored at T.
    (11, C, V, -30_000_000),
]
FUTURE = [
    (1, B, M, 0),
    (1, B, M, 1),
    (1, C, M, DAY - 1),
    (1, D, M, DAY),
    (1, BLOCKED, M, 3),
    (1, A, M, 4),
    (1, 30, M, 5),
    (1, 31, M, 5),
    (1, 8888, M, 6),
    (1, 225, M, 7),
    (1, D, V, 0),
    (1, D, F, 30),
    (2, A, V, 8),
    (2, C, M, 10),
    (99, -70, V, 42),
    (99, -71, M, 60),
    (4, B, M, 60),
    (5, 29, V, 100),
    (1, 32, M, 0),
    (11, A, V, 0),
    (9, A, V, 1),
    (9, A, F, H),
    (9, A, M, 2 * H),
    (9, D, M, 3 * H),
    (2, A, F, 4 * H),
    (2, A, V, 5 * H),
    (10, B, M, 6 * H),
    (10, BLOCKED, V, 7 * H),
    (1, A, V, 8 * H),
    (1, A, F, 9 * H),
]


def fixture(root, events):
    root.mkdir()
    with duckdb.connect() as db:
        db.execute("CREATE TABLE c(item_id INT, microcat_id INT, region_id INT, location_id INT)")
        db.executemany(
            "INSERT INTO c VALUES (?,?,?,?)",
            [
                (A, 10, 1, -2),
                (B, 10, 1, 3),
                (C, 10, 1, -2),
                (D, 10, 1, -2),
                (BLOCKED, 10, 1, -2),
                (29, 10, 0, 3),
                (30, 10, 2, -2),
                (31, 11, 1, -2),
                (32, 10, None, -2),
                (-99, 12, 1, 1),
                (-73, 13, 1, 1),
                (-71, 13, 1, 1),
                (-70, 13, 1, 1),
            ],
        )
        db.execute("INSERT INTO c SELECT range, 20, 1, 99 FROM range(101, 226)")
        db.execute(
            "CREATE TABLE h(user_id INT, item_id INT, event_type VARCHAR, event_time_offset_us BIGINT)"
        )
        if events:
            db.executemany(
                "INSERT INTO h VALUES (?,?,?,?)", [(u, i, k, T + dt) for u, i, k, dt in events]
            )
        db.execute(
            "CREATE TABLE q(request_id VARCHAR, user_id INT, anchor_item_id INT, anchor_view_offset_us BIGINT)"
        )
        db.executemany(
            "INSERT INTO q VALUES (?,?,?,?)",
            [
                ("warm", 1, A, T - H),
                ("large", 1, 101, T - H),
                ("cold", 99, -70, T - H),
                ("singleton", 98, -99, T - H),
            ],
        )
        db.table("c").write_parquet(str(root / "catalog.parquet"))
        db.sql("SELECT * FROM h LEFT JOIN c USING (item_id)").write_parquet(
            str(root / "history.parquet")
        )
        db.table("q").write_parquet(str(root / "requests.parquet"))
    return stats.init(root, root / "index", threads=2)


def generate(d, q, batch=4500):
    with redirect_stdout(StringIO()):
        return list(pool.generate(d, DAY_NO, q, d.path / "compiled", threads=2, batch=batch))


class TemporalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = Path("work/test3")
        scratch.mkdir(parents=True, exist_ok=True)
        run = TemporaryDirectory(dir=scratch)
        cls.addClassCleanup(run.cleanup)
        cls.root = Path(run.name)
        with redirect_stdout(StringIO()):
            cls.past = fixture(cls.root / "past", PAST)
            cls.full = fixture(cls.root / "full", PAST + FUTURE)
            cls.empty = fixture(cls.root / "empty", [])
        cls.q = cls.full.test(cls.root / "full")
        cls.rows = {k: i for i, k in enumerate(cls.q["request"])}
        _, cls.ptr, cls.i, cls.x, cls.names = generate(cls.full, cls.q)[0]

    def items(self, name):
        r = self.rows[name]
        return self.full.item_id[self.i[self.ptr[r] : self.ptr[r + 1]]]

    def features(self, item):
        r = self.rows["warm"]
        (pos,) = np.flatnonzero(self.items("warm") == item)
        return dict(zip(self.names, self.x[self.ptr[r] + pos]))

    def test_future_changes_neither_requests_nor_features(self):
        before, n = self.past.historical(T, 0, 7)
        after, m = self.full.historical(T, 0, 7)
        self.assertEqual(n, m)
        for k in before:
            np.testing.assert_array_equal(before[k], after[k])
        _, ptr, i, x, names = generate(self.past, self.q)[0]
        p0, top0, hot0 = stats.load(self.past, DAY_NO, self.past.path / "compiled")
        p1, top1, hot1 = stats.load(self.full, DAY_NO, self.full.path / "compiled")
        np.testing.assert_array_equal(top0, top1)
        np.testing.assert_array_equal(hot0, hot1)
        self.assertEqual(set(p0), set(p1))
        for key in p0:
            np.testing.assert_array_equal(p0[key], p1[key], err_msg=key)
        self.assertEqual(self.names, names)
        np.testing.assert_array_equal(self.ptr, ptr)
        np.testing.assert_array_equal(self.i, i)
        np.testing.assert_array_equal(self.x, x)
        self.assertTrue(np.all(np.isfinite(x)))

    def test_first_messages_and_full_target_denominator(self):
        d = self.full
        key, sizes = targets(d, T, self.q)
        for k, expected in {
            "warm": {B, C},
            "large": {225},
            "cold": {-71},
            "singleton": set(),
        }.items():
            r = self.rows[k]
            items = d.item_id[key[key // d.n == r] % d.n]
            self.assertEqual(set(items), expected)
            self.assertEqual(sizes[r], len(expected))
        # A true positive outside even the broad candidate pool remains in the denominator.
        self.assertNotIn(225, self.items("large"))
        self.assertEqual(np.count_nonzero((d.u == 2) & (d.k == MSG) & (d.item_id[d.i] == B)), 1)

    def test_directed_contact_and_distinct_buyers(self):
        row = self.features(B)
        # Multiple A visits by buyer 2. Only buyer 2 has a forward A -> message.
        self.assertEqual(row["a_v2m"], 2)  # two visits, one directed donor
        self.assertEqual(row["msg_donors"], 2)
        self.assertEqual(row["cn"], 3)  # buyers 2, 3 and 10 (a favorite)
        self.assertEqual(row["links"], 4)  # buyer 10 contributes through two seeds
        self.assertEqual(row["a_links"], 2)  # two other buyers, only one in forward order
        self.assertEqual(row["msg"], 2)
        self.assertEqual(row["saved"], 1)
        self.assertEqual(self.features(C)["seen"], 1)

    def test_cross_region_path(self):
        row = self.features(D)
        self.assertEqual(row["cross_links"], 3)
        self.assertEqual(row["links"], 3)
        self.assertEqual(row["cn"], 3)
        self.assertGreater(row["cross_weight"], 0)
        self.assertEqual(row["a_links"], 0)
        self.assertGreater(row["v2m"], 0)

    def test_earlier_visit_and_unique_buyers(self):
        row = self.features(C)
        self.assertGreater(row["distant"], 0)
        self.assertEqual(row["a_links"], 1)
        self.assertEqual(row["links"], 3)  # 9 via A, 10 via two other seeds
        self.assertEqual(row["cn"], 2)
        self.assertEqual(row["msg_donors"], 1)
        self.assertEqual(row["msg"], 1)
        for key in ("paired_msg", "intent_match", "contact_similarity", "trusted_msg"):
            self.assertGreater(row[key], 0, key)

    def test_distinct_reach_and_censored_dwell(self):
        row = self.features(C)
        self.assertEqual(row["deep_views"], 1)  # 20 s gap, not the 30 s crossing T
        self.assertEqual(row["users"], 4)
        self.assertEqual(row["reach_6h"], 3)
        self.assertEqual(row["reach_1h"], 2)
        self.assertEqual(row["msg_6h"], 1)
        self.assertEqual(self.features(B)["revisits"], 1)
        self.assertEqual(self.features(B)["fav_6h"], 2)

    def test_taste_excludes_buyers_own_counts(self):
        row = self.features(C)
        self.assertEqual(row["views"], 4)
        self.assertEqual(row["seen"], 1)
        self.assertAlmostEqual(row["taste_other_rate"], np.log(1.4 / 23), places=5)
        self.assertGreater(row["taste_local_intent"], 0)
        self.assertEqual(len([s for s in self.names if s.startswith("taste_")]), 16)

    def test_unique_and_eligible(self):
        for name, n in {"warm": 3, "large": 100, "cold": 2, "singleton": 0}.items():
            items = self.items(name)
            self.assertEqual(len(items), n)
            self.assertEqual(len(set(items)), n)
            self.assertNotIn(self.full.item_id[self.q["a"][self.rows[name]]], items)
        self.assertEqual(set(self.items("warm")), {B, C, D})
        self.assertTrue(set(self.items("large")).issubset(range(102, 226)))

    def test_empty_history(self):
        self.assertEqual(len(self.empty.t), 0)
        _, ptr, i, x, _ = generate(self.empty, self.q)[0]
        self.assertEqual(len(i), 4 + 100 + 2)
        self.assertEqual(ptr[-1], len(i))
        self.assertTrue(np.all(np.isfinite(x)))

    def test_all_cold_batches_and_empty_results(self):
        for key, expected in [("cold", [-73, -71]), ("singleton", [])]:
            q = {name: col[[self.rows[key]]] for name, col in self.q.items()}
            _, ptr, i, x, _ = generate(self.past, q)[0]
            self.assertEqual(self.past.item_id[i].tolist(), expected)
            self.assertEqual(ptr.tolist(), [0, len(expected)])
            self.assertTrue(np.all(np.isfinite(x)))
        self.assertEqual(generate(self.past, {k: v[:0] for k, v in self.q.items()}), [])

    def test_batch_invariance(self):
        for start, ptr, i, x, names in generate(self.full, self.q, batch=1):
            segment = slice(self.ptr[start], self.ptr[start + 1])
            self.assertEqual(self.names, names)
            np.testing.assert_array_equal(self.i[segment], i)
            np.testing.assert_array_equal(self.x[segment], x)

    def test_baseline_small_groups_and_exclusions(self):
        from baseline import popular

        _, order, _ = stats.load(self.full, DAY_NO, self.full.path / "compiled")
        items, b = popular(self.full, self.q, T, order, 10)
        for key, expected in (("warm", {B, C, D}), ("cold", {-73, -71}), ("singleton", set())):
            row = self.rows[key]
            got = self.full.item_id[items[b[row] : b[row + 1]]]
            self.assertEqual(set(got), expected)
        self.assertEqual(np.diff(b)[self.rows["large"]], 10)

    def test_attention_saved_weights_and_list_isolation(self):
        import deep

        folder = Path(__file__).parent
        scores = deep.score(self.x, self.ptr, self.names, folder, 1)
        self.assertTrue(np.all(np.isfinite(scores)))
        for lo, hi in zip(self.ptr[:-1], self.ptr[1:]):
            part = self.x[lo:hi][::-1].copy()
            z = deep.score(part, [0, hi - lo], self.names, folder, 1)
            np.testing.assert_allclose(z[::-1], scores[lo:hi], atol=2e-5, rtol=1e-5)
        with self.assertRaises(ValueError):
            deep.score(self.x, self.ptr, self.names[::-1], folder, 1)

    def test_training_keeps_each_positive_and_fixed_head(self):
        from deep import _batches

        n = 187
        y = np.zeros(n, int)
        y[[0, 15, 16, 85, 186]] = 1
        batches = _batches(np.random.default_rng(42), np.array([0]), np.array([n]), y)
        idx, mask, positive, _ = next(batches)
        self.assertSetEqual(set(idx[positive.numpy()]), set(np.flatnonzero(y)))
        self.assertTrue(set(range(16)).issubset(idx[mask.numpy()]))
        self.assertEqual(len(np.unique(idx[mask.numpy()])), 16 + 3 + 40)


class MetricTest(unittest.TestCase):
    def test_denominator_and_empty_queries(self):
        from selection import quality

        nd, rec = quality(np.array([0, 1, 1]), np.array([0, 2, 2, 3]), np.array([2, 0, 1]))
        np.testing.assert_allclose(nd, [1 / (1 + np.log2(3)), 0.0, 1.0])
        np.testing.assert_allclose(rec, [0.5, 0.0, 1.0])

    def test_ties_and_two_truncations(self):
        from selection import topk, quality

        b = np.array([0, 105, 106, 106])
        item = np.r_[np.arange(105)[::-1], 2]
        j, b = topk(b, item, np.ones(len(item)), 100)
        self.assertEqual(item[j].tolist(), list(range(100)) + [2])
        hits = np.zeros(len(j))
        hits[10] = 1
        nd, rec = quality(hits, b, np.array([2, 0, 0]))
        self.assertEqual(nd[0], 0)
        self.assertEqual(rec[0], 0.5)
        k, b = topk(b, item[j], np.ones(len(j)), 10)
        self.assertEqual(item[j][k].tolist(), list(range(10)) + [2])


if __name__ == "__main__":
    unittest.main()
