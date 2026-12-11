"""Fast CPU tests. Run from ai4s/FengWu with python -m unittest discover -s tools."""

import json
import tempfile
import unittest
from pathlib import Path

import validate


class ValidationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.loss = self.run_dir / "training_loss.jsonl"
        self.reference = self.run_dir / "reference.jsonl"
        self.rows = [
            {"step": i, "train_loss": -2, "val_loss": 1 if i == 1 else 10} for i in range(1, 401)
        ]
        self.write_rows(self.reference)
        self.write_rows(self.loss)
        self.save("resident_data.json", {"refresh_events": [{"epoch": 1}, {"epoch": 201}]})
        self.save("checkpoint_output_policy.json", {"written_epochs": [400]})

    def save(self, name, value):
        (self.run_dir / name).write_text(json.dumps(value), encoding="utf8")

    def write_rows(self, path):
        path.write_text("".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf8")

    def test_global_loss_and_individual_outliers(self):
        self.rows[0]["val_loss"] = 2
        self.rows[0]["train_loss"] = 38
        self.write_rows(self.loss)
        result = validate.compare_losses(self.run_dir, self.reference, 5)
        self.assertEqual(result["train_loss"]["error_percent"], 5)
        self.assertAlmostEqual(result["val_loss"]["error_percent"], 100 / 3991)
        self.assertEqual(result["val_loss"]["rounds_above_threshold"], 1)
        self.rows[0]["train_loss"] += 1
        self.write_rows(self.loss)
        with self.assertRaisesRegex(ValueError, "train_loss"):
            validate.compare_losses(self.run_dir, self.reference, 5)

    def test_missing_or_invalid_step(self):
        self.rows.pop()
        self.write_rows(self.loss)
        with self.assertRaisesRegex(ValueError, "steps"):
            validate.losses(self.loss)

    def test_nonfinite_loss(self):
        self.rows[2]["val_loss"] = float("nan")
        self.write_rows(self.loss)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            validate.losses(self.loss)

    def test_refresh_and_checkpoint(self):
        self.save("checkpoint_output_policy.json", {"written_epochs": [1, 400]})
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            validate.compare_losses(self.run_dir, self.reference, 5)
        self.save("resident_data.json", {"refresh_events": [{"epoch": 1}]})
        with self.assertRaisesRegex(ValueError, "refresh"):
            validate.compare_losses(self.run_dir, self.reference, 5)

    def test_reject_partial_timing(self):
        self.save("timing.json", {"completed": False})
        with self.assertRaisesRegex(ValueError, "final"):
            validate.performance(self.run_dir, "training", "hcu", {})
        self.save(
            "timing.json",
            {
                "completed": True,
                "timing_contract": "user_compute_v3",
                "gpu_pure_compute": {"steps": 39},
            },
        )
        with self.assertRaisesRegex(ValueError, "40 timed"):
            validate.performance(self.run_dir, "inference", "hcu", {})

    def test_reject_wrong_fingerprint(self):
        with self.assertRaisesRegex(ValueError, "SHA256"):
            validate.check_digest(self.loss, "0" * 64)

    def test_reject_missing_forecasts(self):
        with self.assertRaisesRegex(ValueError, "Missing or extra"):
            validate.forecast(self.run_dir, self.reference, 5)
