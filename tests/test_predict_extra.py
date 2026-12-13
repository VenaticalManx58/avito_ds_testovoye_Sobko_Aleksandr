"""быстрые проверки команд без графа, весов и исходных данных."""

import csv
import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


class ExtraPredictionTest(unittest.TestCase):
    def run_cli(self, folder, broken=False, empty=False):
        root = Path(__file__).resolve().parents[1]
        queries = {"request": np.array([] if empty else ["r2", "r1"])}
        data = SimpleNamespace(item_id=np.arange(-10, 10), test=Mock(return_value=queries))
        seen = []

        def fake_ranked(d, day, q, temp, src, threads, batch):
            self.assertIs(d, data)
            self.assertEqual(day, 0)
            self.assertEqual(src, root / "models")
            self.assertEqual(batch, 2100)
            if not empty:
                yield 0, np.array([0, 12, 14]), np.arange(14)

        def fake_verify(path, answer, requests):
            self.assertEqual(requests, "requests_extra.parquet")
            self.assertTrue(answer.name.endswith(".partial.csv"))
            with answer.open(encoding="utf-8", newline="") as stream:
                records = list(csv.DictReader(stream))
            seen.extend(records)
            if broken:
                raise ValueError("verification failed")
            return {"status": "ok", "rows": len(records)}

        with patch.dict(sys.modules, {
            "stats": SimpleNamespace(init=Mock(return_value=data)),
            "run": SimpleNamespace(ranked=fake_ranked),
            "verify": SimpleNamespace(verify=fake_verify),
        }):
            spec = importlib.util.spec_from_file_location("extra_under_test", root / "src" / "predict_extra.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        with patch.object(sys, "argv", ["predict_extra.py", "--data", folder, "--out", folder]):
            module.main()
        data.test.assert_called_once_with(Path(folder), "requests_extra.parquet")
        return seen

    def test_extra_requests_original_order_and_top10(self):
        with TemporaryDirectory() as folder:
            rows = self.run_cli(folder)
            self.assertEqual([r["request_id"] for r in rows], ["r2", "r1"])
            self.assertEqual(rows[0]["item_ids"], " ".join(map(str, range(-10, 0))))
            self.assertEqual(rows[1]["item_ids"], "2 3")
            self.assertTrue((Path(folder) / "answer_extra.csv").is_file())
            self.assertTrue((Path(folder) / "reports" / "verification_extra.json").is_file())
            self.assertFalse((Path(folder) / "answer_extra.partial.csv").exists())

    def test_failed_verification_never_publishes_final_file(self):
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "verification failed"):
                self.run_cli(folder, broken=True)
            self.assertFalse((Path(folder) / "answer_extra.csv").exists())
            self.assertFalse((Path(folder) / "reports" / "verification_extra.json").exists())

    def test_empty_request_file(self):
        with TemporaryDirectory() as folder:
            self.assertEqual(self.run_cli(folder, empty=True), [])
            self.assertEqual((Path(folder) / "answer_extra.csv").read_text(), "request_id,item_ids\n")


if __name__ == "__main__":
    unittest.main()
