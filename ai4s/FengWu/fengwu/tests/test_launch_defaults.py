import ast

"""CPU-only launch-policy tests; no Torch, Docker or real exec."""

import contextlib
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.launch_defaults import apply_defaults, new_run_id
from scripts.site_launch import runtime_environment


class CapturedExec(BaseException):
    def __init__(self, exe, args):
        self.exe, self.argv, self.environment = exe, args, dict(os.environ)


def capture_exec(exe, args):
    raise CapturedExec(exe, args)


class LaunchDefaultsTests(unittest.TestCase):
    def defaults(self, platform, workload, env=None, run_id="test"):
        return apply_defaults(
            platform, workload, env or {}, "/host/project", "/container/project", run_id
        )

    def test_all_domestic_train_defaults_are_optimized_background(self):
        for platform in ("ascend", "metax", "mthreads", "thead"):
            env = self.defaults(platform, "train")
            self.assertEqual(env["FENGWU_FLAGGEMS"], "on")
            self.assertEqual(env[f"FENGWU_{platform.upper()}_TRAIN_OPT"], "on")
            self.assertEqual(env["FENGWU_BACKGROUND"], "1")
            self.assertEqual(env["FENGWU_OUTDIR"], "/container/project/debug_results")
            self.assertIn(env["FENGWU_DESC"], env["FENGWU_LOG"])
            self.assertNotIn("FENGWU_CONFIG", env)

    def test_inference_40_steps_and_independent_output(self):
        for platform in ("ascend", "metax", "mthreads", "thead", "h100", "hcu"):
            first = self.defaults(platform, "infer", run_id="one")
            second = self.defaults(platform, "infer", run_id="two")
            self.assertEqual(first["FENGWU_PREDICT_STEPS"], "40")
            self.assertNotEqual(first["FENGWU_OUTPUT_DIR"], second["FENGWU_OUTPUT_DIR"])
            self.assertIn(first["FENGWU_RUN_TAG"], first["FENGWU_LOG"])

    def test_h100_native_training_and_actual_inductor_inference(self):
        train = self.defaults("h100", "train")
        infer = self.defaults("h100", "infer")
        self.assertEqual(train["FENGWU_FLAGGEMS"], "off")
        self.assertNotIn("FENGWU_TORCH_COMPILE", train)
        self.assertEqual(infer["FENGWU_TORCH_COMPILE"], "on")
        self.assertNotIn("FENGWU_FP32_ACCEL", train)

    def test_hcu_preserves_native_precision_and_no_fake_training_optimizer(self):
        env = self.defaults("hcu", "train")
        self.assertEqual(env["FENGWU_FLAGGEMS"], "on")
        self.assertNotIn("FENGWU_HCU_TRAIN_OPT", env)
        self.assertEqual(runtime_environment("hcu", "train", {})["FENGWU_FP32_ACCEL"], "auto")

    def test_generated_background_log_is_the_actual_log_path(self):
        source = (ROOT / "scripts/site_launch.py").read_text(encoding="utf8")
        assignments = {
            ast.dump(n) for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Assign)
        }
        for expr in ("log = Path(env['FENGWU_LOG'])", "env['HIP_VISIBLE_DEVICES'] = physical"):
            self.assertIn(ast.dump(ast.parse(expr).body[0]), assignments)

    def test_explicit_user_overrides_preserved_without_mutation(self):
        inherited = {
            "FENGWU_DESC": "mine",
            "FENGWU_LOG": "/my/log",
            "FENGWU_CONFIG": "/my/config",
            "FENGWU_OUTDIR": "/my/output",
            "FENGWU_METAX_TRAIN_OPT": "off",
            "FENGWU_BACKGROUND": "0",
            "FENGWU_FP32_ACCEL": "off",
        }
        original = dict(inherited)
        env = self.defaults("metax", "train", inherited)
        self.assertEqual(inherited, original)
        for key, value in inherited.items():
            self.assertEqual(env[key], value)

    def test_explicit_FG_off_does_not_force_project_optimization(self):
        for phase in ("train", "infer"):
            env = self.defaults("metax", phase, {"FENGWU_FLAGGEMS": "off"})
            self.assertEqual(env[f"FENGWU_METAX_{phase.upper()}_OPT"], "off")

    def test_default_policy_never_selects_or_changes_devices(self):
        env = self.defaults(
            "mthreads", "train", {"FENGWU_DEVICE": "0", "MUSA_VISIBLE_DEVICES": "7"}
        )
        self.assertEqual(env["MUSA_VISIBLE_DEVICES"], "7")
        self.assertEqual(env["FENGWU_DEVICE"], "0")

    def test_original_native_precision_defaults_unchanged(self):
        for platform, phase, expected in (
            ("ascend", "train", "auto"),
            ("ascend", "infer", "on"),
            ("metax", "train", "on"),
            ("thead", "infer", "on"),
        ):
            env = runtime_environment(platform, phase, {})
            self.assertEqual(self.defaults(platform, phase, env)["FENGWU_FP32_ACCEL"], expected)

    def test_unique_run_id_and_no_device_library_import(self):
        self.assertNotEqual(new_run_id(), new_run_id())
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("triton", sys.modules)

    def run_adapter(self, host, sites, env=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / ".fengwu_unified"
            folder.mkdir()
            adapter = folder / "site_adapter.py"
            adapter.write_bytes((ROOT / "scripts/site_adapter.py").read_bytes())
            (folder / "sites.json").write_text(json.dumps(sites))
            (root / ".applepen_before_unified.sh").touch()
            with (
                patch.dict(os.environ, env or {}, clear=True),
                patch("socket.gethostname", return_value=host),
                patch("os.execv", side_effect=capture_exec),
                patch.object(sys, "argv", [str(adapter), "7"]),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                try:
                    runpy.run_path(str(adapter))
                except CapturedExec as result:
                    return result
            self.fail("Adapter did not dispatch")

    def test_host_adapter_passes_site_identity_without_vendor_logic(self):
        sites = {
            "qualified": {
                "container": "yl-test",
                "workload": "train",
                "default_device": 0,
                "release": "/release",
                "defaults": {"FENGWU_CONFIG": "/formal"},
            }
        }
        result = self.run_adapter("qualified", sites)
        self.assertEqual(result.environment["FENGWU_CONTAINER"], "yl-test")
        self.assertEqual(result.environment["FENGWU_CONFIG"], "/formal")
        self.assertEqual(result.argv[-2:], ["train", "7"])

    def test_unpromoted_host_retains_existing_fallback(self):
        result = self.run_adapter("blocked101", {})
        self.assertEqual(result.exe, "/bin/bash")
        self.assertTrue(result.argv[1].endswith(".applepen_before_unified.sh"))


if __name__ == "__main__":
    unittest.main()
