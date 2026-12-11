"""CPU packaging/lifecycle checks; device acceptance is a separate ledger."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def adapter():
    path = ROOT / "FengWu_train/utils/hcu_train_opt/__init__.py"
    spec = importlib.util.spec_from_file_location("hcu_training_cpu_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HcuTraining(unittest.TestCase):
    def test_frozen_source_and_scientific_policy(self):
        contract = adapter().verify_sources()
        self.assertEqual(contract["runtime"]["architecture"], "gfx938")
        self.assertEqual(contract["policy"]["native_precision"], [False, True, "highest"])
        self.assertFalse(contract["policy"]["AMP"])
        self.assertEqual(len(contract["unused"]), 8)
        self.assertEqual(contract["acceptance"]["coverage"]["numerator"], 33)
        self.assertEqual(
            contract["acceptance"]["latest_user_minimum_relative_H100_MFU_percent"], 80
        )

    def test_only_two_exact_matrix_shapes(self):
        value = json.loads((ROOT / "fengwu_gems/training/hcu/bmm_shapes.json").read_text())
        self.assertEqual(len(value["selection"]), 2)
        self.assertTrue(all(row["comparison"]["max_abs"] == 0 for row in value["selection"]))
        self.assertEqual(value["private_math_mode"], 0)
        self.assertTrue(value["vendor_BLAS_is_not_FG"])

    def test_no_research_or_precision_trial_runtime_dependency(self):
        for path in (ROOT / "fengwu_gems/training/hcu").glob("*.py"):
            text = path.read_text(encoding="utf8")
            for forbidden in (
                "TempFile/",
                "blas_selection.json",
                "training_streams",
                "gelu_hcu",
                "torch.compile(",
            ):
                self.assertNotIn(forbidden, text, str(path))

    def test_hcu_is_in_training_dispatch(self):
        from fengwu_runtime.optimization import _BACKENDS

        self.assertIn("hcu", _BACKENDS)

    def test_one_shot_installs_after_original_train_and_restores(self):
        module = adapter()
        events = []

        class Model:
            def named_parameters(self):
                return iter(())

            def state_dict(self):
                return {}

            def train(self, mode=True):
                events.append(("original_train", mode))
                return self

        model = Model()
        trainer = SimpleNamespace(model={"lgunet_all": model}, optimizer={})
        logger = SimpleNamespace(info=lambda *args: None)

        def install(value):
            self.assertIs(value, trainer)
            events.append(("install", True))
            return {}, lambda: events.append(("close", True))

        fake = SimpleNamespace(install=install)
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(sys.modules, {"fengwu_gems.training.hcu": fake}),
        ):
            session = module.Session(
                trainer, model, SimpleNamespace(run_dir=root), logger, {"acceptance": {}}
            )
            model.train(False)
            self.assertFalse(session.installed)
            model.train(True)
            model.train(True)
            self.assertEqual(
                events[:3], [("original_train", False), ("original_train", True), ("install", True)]
            )
            self.assertEqual(events.count(("install", True)), 1)
            session.close()
            session.close()
            self.assertEqual(events.count(("close", True)), 1)
            self.assertNotIn("train", model.__dict__)
            value = json.loads((Path(root) / "hcu_training_optimization.json").read_text())
            self.assertTrue(value["uninstalled"])
            self.assertTrue(value["parameter_optimizer_state_dict_bindings_unchanged"])

    def test_off_does_not_load_device_helpers(self):
        module = adapter()
        logger = SimpleNamespace(info=lambda *args: None)
        with patch.dict("os.environ", {"FENGWU_HCU_TRAIN_OPT": "off"}):
            self.assertIsNone(
                module.maybe_enable(None, SimpleNamespace(platform="hcu"), {}, None, logger)
            )
