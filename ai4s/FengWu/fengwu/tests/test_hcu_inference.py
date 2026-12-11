"""CPU-only qualification/package regression checks, not GPU acceptance."""

import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class HcuInference(unittest.TestCase):
    def test_contract_and_frozen_shape_policy(self):
        path = ROOT / "FengWu/networks/utils/hcu_infer_opt/gfx938.py"
        spec = importlib.util.spec_from_file_location("hcu_admission_cpu_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        contract = module.verify_sources()
        self.assertEqual(contract["runtime"]["architecture"], "gfx938")
        self.assertEqual(contract["policy"]["workers"], 2)
        policy = json.loads((ROOT / "fengwu_gems/inference/hcu/qualified_shapes.json").read_text())
        self.assertEqual(len(policy["selection"]), 8)
        self.assertEqual({x["strategy"] for x in policy["selection"]}, {"fast_mul", "native_xf32"})
        self.assertEqual(len(contract["inference_asset_SHA256"]), 4)

    def test_no_runtime_research_directory_dependency(self):
        for path in (ROOT / "fengwu_gems/inference/hcu").glob("*.py"):
            source = path.read_text(encoding="utf8")
            for forbidden in (
                "hygon_infer_mfu_",
                "root/'phases'",
                "linear_components_collect.json",
                "TempFile/",
            ):
                self.assertNotIn(forbidden, source, str(path))

    def test_user_peak_170T(self):
        from fengwu_runtime.accounting import mfu_record

        result = mfu_record(
            {
                "state": "segmented_complete",
                "effective_TFLOP": 651.6,
                "gpu_pure_compute_s": 26.17359589471016,
            },
            "hcu",
        )
        self.assertEqual(result["peak_TFLOPS"], 170)
        self.assertAlmostEqual(result["MFU_percent"], 14.64430486315122)
