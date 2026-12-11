import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fengwu_runtime.checkpoint_output import write_epoch_checkpoint


class CheckpointOutputTests(unittest.TestCase):
    def trainer(self):
        class Trainer:
            whether_save_checkpoint = True
            save_best, save_last = True, False
            metric_best = 1000
            logger = type("Logger", (), {"info": lambda *args: None})()

            def __init__(self):
                self.writes = []

            def whether_save_best(self, metric):
                if metric < self.metric_best:
                    self.metric_best = metric
                    return True
                return False

            def save_checkpoint(self, epoch, directory, save_type):
                self.writes.append((epoch + 1, save_type, self.metric_best))

        return Trainer()

    def test_final_saved_even_when_final_validation_is_not_best(self):
        trainer = self.trainer()
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict("os.environ", {"FENGWU_CHECKPOINT_OUTPUT": "last"}),
        ):
            for epoch, metric in enumerate((3.0, 1.0, 2.0)):
                write_epoch_checkpoint(trainer, epoch, 3, folder, metric)
                if epoch < 2:
                    self.assertFalse(trainer.writes)
            self.assertEqual(trainer.writes, [(3, "save_latest", 1.0)])
            self.assertEqual(
                json.loads((Path(folder) / "checkpoint_output_policy.json").read_text())[
                    "written_epochs"
                ],
                [3],
            )

    def test_legacy_and_last_track_the_same_running_best(self):
        last, legacy = self.trainer(), self.trainer()
        with tempfile.TemporaryDirectory() as folder:
            for epoch, metric in enumerate((3.0, 1.0, 2.0)):
                with patch.dict("os.environ", {"FENGWU_CHECKPOINT_OUTPUT": "last"}):
                    write_epoch_checkpoint(last, epoch, 3, folder, metric)
                with patch.dict("os.environ", {"FENGWU_CHECKPOINT_OUTPUT": "legacy"}):
                    write_epoch_checkpoint(legacy, epoch, 3, folder, metric)
                self.assertEqual(last.metric_best, legacy.metric_best)
        self.assertEqual(len(legacy.writes), 2)

    def test_disabled_checkpoint_does_not_write_or_update_best(self):
        trainer = self.trainer()
        trainer.whether_save_checkpoint = False
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict("os.environ", {"FENGWU_CHECKPOINT_OUTPUT": "last"}),
        ):
            write_epoch_checkpoint(trainer, 0, 1, folder, -10)
            self.assertEqual(trainer.writes, [])
            self.assertEqual(trainer.metric_best, 1000)
