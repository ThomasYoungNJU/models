"""H100 compiler admission stays strict without importing a real Torch runtime."""

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "h100_admission_test", ROOT / "FengWu/networks/utils/h100_infer_opt.py"
)
ADAPTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ADAPTER)


class H100Admission(unittest.TestCase):
    def test_explicit_off_keeps_original_model(self):
        model = object()
        with patch.dict(os.environ, {"FENGWU_TORCH_COMPILE": "off"}):
            result, state = ADAPTER.configure(model, SimpleNamespace(platform="nvidia"), {})
        self.assertIs(result, model)
        self.assertFalse(state.enabled)

    def test_non_nvidia_never_installs_compile(self):
        for platform in ("ascend", "metax", "mthreads", "thead", "hcu"):
            with self.subTest(platform=platform):
                model = object()
                with patch.dict(os.environ, {"FENGWU_TORCH_COMPILE": "on"}):
                    result, state = ADAPTER.configure(model, SimpleNamespace(platform=platform), {})
                self.assertIs(result, model)
                self.assertFalse(state.enabled)

    def test_invalid_mode_fails_before_torch_import(self):
        with patch.dict(os.environ, {"FENGWU_TORCH_COMPILE": "unknown"}):
            with self.assertRaises(ValueError):
                ADAPTER.configure(object(), SimpleNamespace(platform="nvidia"), {})

    def test_explicit_on_rejects_wrong_framework_without_compiling(self):
        fake = ModuleType("torch")
        fake.__version__ = "unqualified"
        fake.float32 = object()
        fake.cuda = SimpleNamespace(get_device_name=lambda: "NVIDIA H100")
        fake.is_autocast_enabled = lambda device: False
        model = SimpleNamespace(
            training=False, parameters=lambda: [SimpleNamespace(dtype=fake.float32)]
        )
        with patch.dict(sys.modules, {"torch": fake}):
            with patch.dict(os.environ, {"FENGWU_TORCH_COMPILE": "on"}):
                with self.assertRaisesRegex(RuntimeError, "unqualified Torch version"):
                    ADAPTER.configure(
                        model, SimpleNamespace(platform="nvidia"), {"state": "disabled"}
                    )


if __name__ == "__main__":
    unittest.main()
