"""проверки загрузки настроек и сохранения оценок ранжирования."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import sys
from unittest.mock import patch

import numpy as np

from samples import write_record
from selection import infer, load_config, save_config

ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTest(unittest.TestCase):
    def test_submitted_settings_reference_saved_weights(self):
        settings = load_config(ROOT / "models")
        weights = {"deep": "deep.pt", "xendcg": "xendcg.txt", "yeti": "yeti.cbm"}
        for stage in ["retrieval", "ranking"]:
            for name in settings[stage]["models"]:
                scale = settings[stage]["scale"][name]
                self.assertTrue(np.isfinite(scale) and scale > 0)
                if name != "pre":
                    self.assertIn(name, weights)
                    self.assertTrue((ROOT / "models" / weights[name]).is_file())

    def test_settings_follow_source_and_are_not_cached(self):
        original = load_config(ROOT / "models")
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
                    # оценка зависит от списка, чтобы проверить повторный проход скоринга.
                    for start, end in zip(ptr[:-1], ptr[1:]):
                        if end > start:
                            score[start:end] += x[start:end, 1].mean() * x[start:end, 2]
                return score

        settings = load_config(ROOT / "models")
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

    def test_prediction_defaults_to_models_directory(self):
        import run

        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            argv = ["run.py", "--data", temporary, "--out", temporary,
                    "--cache", str(folder / "index"), "--temp", str(folder / "cache")]
            with patch.object(sys, "argv", argv), patch.object(run.stats, "init", return_value=object()), patch.object(run, "predict") as predict:
                run.main()
            self.assertEqual(predict.call_args.args[3], ROOT / "models")
            self.assertEqual(run.config(predict.call_args.args[3]), load_config(ROOT / "models"))

    def test_report_writer_creates_reports_directory(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "reports" / "validation.json"
            write_record({"ndcg10": 0.18283}, path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"ndcg10": 0.18283})


if __name__ == "__main__":
    unittest.main()
