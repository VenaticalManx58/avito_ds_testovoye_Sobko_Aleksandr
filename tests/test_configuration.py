"""Configuration follows the weights directory and preserves ranking scores."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from samples import write_record
from selection import infer, load_config, save_config

ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTest(unittest.TestCase):
    def test_submitted_settings_match_development_record(self):
        recorded = json.loads((ROOT / "reports" / "development.json").read_text(encoding="utf-8"))
        self.assertEqual(load_config(ROOT), recorded["configuration"])

    def test_settings_follow_source_and_are_not_cached(self):
        original = load_config(ROOT)
        changed = deepcopy(original)
        changed["retrieval"]["scale"]["deep"] = 3.25
        with TemporaryDirectory() as temporary:
            a, b = Path(temporary) / "weights_a", Path(temporary) / "weights_b"
            save_config(original, a)
            save_config(changed, b)
            self.assertEqual(load_config(a), original)
            self.assertEqual(load_config(b), changed)
            save_config(changed, a)
            self.assertEqual(load_config(a), changed)
            self.assertFalse((a / "selection.json").exists())

    def test_roundtrip_preserves_both_ranking_stages(self):
        class Scores:
            def predict(self, key, x, ptr, names):
                score = x[:, {"deep": 0, "xendcg": 1, "yeti": 2}[key]].copy()
                if key == "deep":
                    # A list-dependent output exercises the second scoring pass.
                    for start, end in zip(ptr[:-1], ptr[1:]):
                        if end > start:
                            score[start:end] += x[start:end, 1].mean() * x[start:end, 2]
                return score

        settings = load_config(ROOT)
        x = np.random.default_rng(42).normal(size=(133, 3))
        ptr = np.array([0, 130, 133, 133])
        item = np.arange(133)[::-1]
        before = infer(Scores(), settings, x, ptr, item, ["a", "b", "c"])
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            save_config(settings, folder)
            after = infer(Scores(), load_config(folder), x, ptr, item, ["a", "b", "c"])
        for expected, actual in zip(before, after):
            np.testing.assert_array_equal(expected, actual)
        self.assertEqual(before[1].tolist(), [0, 100, 103, 103])

    def test_report_writer_creates_reports_directory(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "reports" / "validation.json"
            write_record({"ndcg10": 0.18283}, path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"ndcg10": 0.18283})


if __name__ == "__main__":
    unittest.main()
