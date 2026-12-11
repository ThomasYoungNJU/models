import ast
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fengwu_gems.coverage import calculate
from fengwu_gems.loader import SupplementFinder
from fengwu_runtime.compute_time import ComputeTotals, ComputeWindow, inference_compute
from fengwu_runtime.metrics import summarize, trace_activities, union_ns
from fengwu_runtime.optimization import InferenceSession
from fengwu_runtime.timing import final_summary, report


class MetricsTests(unittest.TestCase):
    def test_union_overlap_and_gaps(self):
        self.assertEqual(union_ns([(0, 5), (3, 9), (12, 15), (4, 6)]), 12)
        self.assertEqual(union_ns([]), 0)

    def test_only_host_device_copy_removed(self):
        def event(name, ts, dur, cat):
            return {"ph": "X", "name": name, "ts": ts, "dur": dur, "cat": cat, "args": {}}

        trace = {
            "traceEvents": [
                event("UNMATCHED", 0, 10, "kernel"),
                event("optimizer", 8, 4, "kernel"),
                event("Memcpy HtoD", 0, 50, "gpu_memcpy"),
                event("Memcpy DtoH", 0, 40, "gpu_memcpy"),
                event("Memcpy DtoD", 14, 3, "gpu_memcpy"),
                event("unknown copy", 20, 3, "gpu_memcpy"),
                event("memset", 24, 3, "gpu_memset"),
                event("aten::parent", 0, 1000, "cpu_op"),
            ]
        }
        result = summarize(trace_activities(trace, "thead"), 65.16)
        self.assertAlmostEqual(result["gpu_pure_compute_s"], 21e-6)
        self.assertEqual(result["retained_count"], 5)
        self.assertEqual(result["removed_host_transfer_count"], 2)

    def test_ascend_mix_container_not_double_counted(self):
        def event(name, start, duration, task):
            return {
                "ph": "X",
                "pid": 2,
                "tid": 1,
                "name": name,
                "ts": start,
                "dur": duration,
                "args": {"Task Type": task, "Task Id": 3},
            }

        trace = {
            "traceEvents": [
                {"ph": "M", "pid": 2, "name": "process_name", "args": {"name": "Ascend Hardware"}},
                event("container", 0, 100, "MIX_AIC"),
                event("actual", 3, 5, "KERNEL_AIC"),
            ]
        }
        result = summarize(trace_activities(trace, "ascend"))
        self.assertAlmostEqual(result["gpu_pure_compute_s"], 5e-6)

    def test_ordinary_output_never_fabricates_gpu_time(self):
        lines = []
        result = report(12.0, lines.append)
        self.assertIsNone(result["gpu_pure_compute"]["gpu_pure_compute_s"])
        self.assertNotIn("hardware_activity_diagnostic", result)

    def test_empty_trace_rejected(self):
        with self.assertRaises(ValueError):
            trace_activities({"traceEvents": []}, "metax")

    def test_training_end_to_end_is_whole_program_not_trainer(self):
        lines = []
        totals = ComputeTotals()
        totals.add({"seconds": 12, "method": "test_event"}, "train")
        totals.add({"seconds": 3, "method": "test_event"}, "validation")
        value = report(45, lambda _: None, workload="train", compute_timing=totals.result())
        result = final_summary(value, 58, lines.append, workload="train", launch_elapsed_s=60)
        text = "\n".join(lines)
        self.assertIn("GPU上纯计算时间：15.000000 秒", text)
        self.assertEqual(result["end_to_end_s"], 60)
        self.assertEqual(result["trainer_call_s"], 45)
        self.assertLess(text.index("GPU上纯计算时间"), text.index("端到端时间"))
        self.assertIn("45.000000", text)
        self.assertIn("58.000000", text)
        self.assertTrue(result["completed"])

    def test_final_ordinary_banner_has_compute_without_profiler(self):
        lines = []
        value = report(
            10, lambda _: None, compute_timing=inference_compute(7, 1, 40, include_cpu_math=True)
        )
        final_summary(value, 15, lines.append, workload="infer")
        text = "\n".join(lines)
        self.assertIn("GPU上纯计算时间：8.000000 秒", text)
        self.assertIn("accelerator compute：7.000000 秒", text)
        self.assertNotIn("未采集", text)
        self.assertIn("不含空跑/初始化/NC写盘", text)

    def test_final_failed_banner_is_not_success(self):
        lines = []
        value = final_summary(None, 3, lines.append, workload="train", completed=False)
        self.assertFalse(value["completed"])
        self.assertIn("未完成/未执行有效负载", "\n".join(lines))

    def test_final_banner_and_json_persist_with_explicit_scopes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "timing.json"
            value = report(10, lambda _: None, compute_timing=inference_compute(7, 1, 40))
            final_summary(value, 12, lambda _: None, workload="infer", output=path)
            result = json.loads(path.read_text(encoding="utf8"))
            self.assertEqual(result["program_total_s"], 12)
            self.assertEqual(result["end_to_end_s"], 10)
            self.assertEqual(result["gpu_pure_compute"]["gpu_pure_compute_s"], 7)
            self.assertTrue(result["final_summary_lines"])

    def test_actual_hardware_controls_retained(self):
        rows = [
            {"start_ns": 0, "end_ns": 1000, "copy_direction": None, "kind": "kernel"},
            {"start_ns": 2000, "end_ns": 2020, "copy_direction": None, "kind": "control"},
        ]
        value = summarize(rows)
        self.assertEqual(value["retained_count"], 2)
        self.assertAlmostEqual(value["gpu_pure_compute_s"], 1020e-9)


class CoverageTests(unittest.TestCase):
    def test_project_kinds_included_without_shrinking_D(self):
        evidence = [
            {
                "origin": "project_flaggems",
                "source_sha256": "abc",
                "successful_launch": True,
                "hardware_link": "trace/42",
                "semantic_kinds": ["clone", "copy_"],
            }
        ]
        result = calculate(["clone", "copy_", "mm"], evidence)
        self.assertEqual((result["numerator"], result["denominator"]), (2, 3))
        evidence[0]["successful_launch"] = False
        self.assertEqual(calculate(["clone", "mm"], evidence)["numerator"], 0)


class OrdinaryComputeTests(unittest.TestCase):
    def test_short_runs_exclude_first_phase_batches_and_matching_work(self):
        from unittest.mock import patch

        from fengwu_runtime.compute_time import configure_training_accounting

        with (
            patch("fengwu_runtime.compute_time._TRAINING_SCOPE", {}),
            patch.dict("os.environ", {}, clear=True),
        ):
            scope = configure_training_accounting({"trainer": {"max_epoch": 2}})
            meter = ComputeTotals()
            for seconds in (10, 2, 3):
                meter.add({"seconds": seconds, "method": "events"}, "train")
            for seconds in (5, 1):
                meter.add({"seconds": seconds, "method": "events"}, "validation")
            result = meter.result()
        self.assertEqual(scope["run_kind"], "short")
        self.assertEqual(result["gpu_pure_compute_s"], 6)
        self.assertEqual(result["raw_compute_s"], 21)
        self.assertEqual(result["phases"]["train"]["steps"], 2)
        self.assertEqual(result["phases"]["validation"]["steps"], 1)
        self.assertAlmostEqual(result["effective_TFLOP"], 2 * 65.16 + 16.29)
        self.assertEqual(result["raw_phases"]["train"]["steps"], 3)
        lines = []
        final_summary(
            report(30, workload="train", compute_timing=result), 35, lines.append, workload="train"
        )
        self.assertIn("短测已剔除，计算量同步扣除", "\n".join(lines))

    def test_no_steady_batch_is_not_fabricated_as_zero(self):
        meter = ComputeTotals(scope={"run_kind": "short"})
        meter.add({"seconds": 10, "method": "events"}, "train")
        result = meter.result()
        self.assertEqual(result["state"], "no_steady_steps")
        self.assertIsNone(result["gpu_pure_compute_s"])

    def test_long_scope_and_user_selected_65T_peak(self):
        from unittest.mock import patch

        from fengwu_runtime.accounting import mfu_record
        from fengwu_runtime.compute_time import configure_training_accounting

        with (
            patch("fengwu_runtime.compute_time._TRAINING_SCOPE", {}),
            patch.dict("os.environ", {}, clear=True),
        ):
            scope = configure_training_accounting({"trainer": {"max_epoch": 400}})
            self.assertEqual(scope["run_kind"], "long")
            meter = ComputeTotals()
            meter.add({"seconds": 2, "method": "events"}, "train")
            result = meter.result()
            self.assertEqual(result["gpu_pure_compute_s"], 2)
            self.assertEqual(mfu_record(result, "thead")["peak_TFLOPS"], 65)
            self.assertEqual(mfu_record(result, "hcu")["peak_TFLOPS"], 170)
            self.assertIsNotNone(mfu_record(result, "hcu")["MFU_percent"])

    def test_all_training_and_validation_included(self):
        meter = ComputeTotals()
        for _ in range(2400):
            meter.add({"seconds": 2, "method": "events"}, "train")
        for _ in range(800):
            meter.add({"seconds": 0.5, "method": "events"}, "validation")
        value = meter.result()
        self.assertEqual(value["gpu_pure_compute_s"], 5200)
        self.assertEqual(value["phases"]["train"]["steps"], 2400)
        self.assertEqual(value["phases"]["validation"]["steps"], 800)
        self.assertEqual(value["phases"]["train"]["first_step_s"], 2)

    def test_snapshot_not_mutated_by_later_steps(self):
        meter = ComputeTotals()
        meter.add({"seconds": 2, "method": "events"}, "train")
        value = meter.result()
        meter.add({"seconds": 3, "method": "events"}, "train")
        self.assertEqual(value["phases"]["train"]["steps"], 1)
        self.assertEqual(meter.result()["gpu_pure_compute_s"], 5)

    def test_invalid_and_missing_durations_rejected(self):
        for duration in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                inference_compute(duration, 0, 40)
        missing = ComputeTotals()
        missing.add(None, "train")
        self.assertEqual(missing.result()["state"], "incomplete_segments")
        self.assertIsNone(missing.result()["gpu_pure_compute_s"])
        self.assertIsNone(ComputeTotals().result()["gpu_pure_compute_s"])

    def test_event_window_brackets_completed_compute_not_H2D_or_D2H(self):
        class Event:
            def synchronize(self):
                calls.append("wait_compute")

        class Runtime:
            def synchronize(self):
                calls.append("drain_input")

            def record_event(self):
                calls.append("event")
                return Event()

            def event_ready(self, event):
                return False

            def event_elapsed_seconds(self, start, end):
                return 0.75

        calls = []
        window = ComputeWindow(Runtime())
        calls.append("model_backward_optimizer")
        result = window.finish()
        calls.append("scalar_download")
        self.assertEqual(
            calls,
            [
                "drain_input",
                "event",
                "model_backward_optimizer",
                "event",
                "wait_compute",
                "scalar_download",
            ],
        )
        self.assertEqual(result["seconds"], 0.75)
        self.assertEqual(result["method"], "device_stream_event_segment")

    def test_unsupported_events_use_completed_wall_not_enqueue(self):
        from unittest.mock import patch

        class Runtime:
            def synchronize(self):
                calls.append("sync")

            def record_event(self):
                return None

        calls = []
        with patch("fengwu_runtime.compute_time.time.perf_counter", side_effect=[10, 13, 13.1]):
            value = ComputeWindow(Runtime()).finish()
        self.assertEqual(calls, ["sync", "sync"])
        self.assertEqual(value["seconds"], 3)
        self.assertEqual(value["method"], "synchronized_compute_wall_fallback")


class OrchestrationTests(unittest.TestCase):
    def test_metax_loss_layout_source_pin_matches_timing_source(self):
        import hashlib

        spec = importlib.util.spec_from_file_location(
            "loss_layout_pin", ROOT / "FengWu_train/utils/metax_train_opt/flat_loss.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        owner = ROOT / "FengWu_train/models/model.py"
        tree = ast.parse(owner.read_text(encoding="utf8"))
        self.assertTrue(
            any(isinstance(n, ast.FunctionDef) and n.name == "Possloss" for n in ast.walk(tree))
        )
        self.assertEqual(module.FORMAL, hashlib.sha256(owner.read_bytes()).hexdigest())

    def test_all_qualified_training_helper_pins_match(self):
        import hashlib

        for path in (ROOT / "FengWu_train/utils").glob("*_train_opt/contract.json"):
            for name, want in json.loads(path.read_text()).get("helper_sources", {}).items():
                with self.subTest(contract=str(path), helper=name):
                    self.assertEqual(
                        hashlib.sha256((path.parent / name).read_bytes()).hexdigest(), want
                    )

    def test_training_clock_has_host_and_direct_python_paths(self):
        from unittest.mock import patch

        from fengwu_runtime.run_clock import training_elapsed

        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(training_elapsed(5, 10_000_000_000), (5, "python_entry_to_completion"))
        with (
            patch.dict("os.environ", {"FENGWU_TRAIN_START_NS": "8000000000"}, clear=True),
            patch("fengwu_runtime.run_clock.time.time_ns", return_value=15_000_000_000),
        ):
            self.assertEqual(
                training_elapsed(5, 10_000_000_000), (7, "host_launcher_to_completion")
            )
        with patch.dict("os.environ", {"FENGWU_TRAIN_START_NS": "11000000000"}, clear=True):
            with self.assertRaises(ValueError):
                training_elapsed(5, 10_000_000_000)

    def test_inference_primary_uses_exact_original_accumulator(self):
        self.assertEqual(inference_compute(7, 0.01, 40)["gpu_pure_compute_s"], 7)
        self.assertEqual(
            inference_compute(7, 1, 40, include_cpu_math=True)["gpu_pure_compute_s"], 8
        )

    def test_formal_loop_has_a_separate_untimed_warmup(self):
        text = (ROOT / "FengWu/networks/run_fengwu.py").read_text(encoding="utf8")
        self.assertLess(text.index("3e. Untimed warmup step"), text.index("t_loop_start ="))
        tree = ast.parse(text)
        prep = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "prepare_inference"
        )
        body = ast.unparse(prep)
        self.assertIn("initial_input.clone", body)
        self.assertIn("torch.set_rng_state", body)
        self.assertNotIn("inference_result", body)

    def test_provenance_current_hashes_are_not_stale(self):
        import hashlib

        records = json.loads((ROOT / "provenance.json").read_text())
        for name, record in records.items():
            with self.subTest(source=name):
                actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                self.assertEqual(record["current_sha256"], actual)
                self.assertEqual(
                    record["byte_identical_to_original"], actual == record["original_sha256"]
                )

    def test_host_runtime_controls_forwarded_not_silently_lost(self):
        from scripts.site_launch import runtime_environment

        env = runtime_environment(
            "metax",
            "train",
            {
                "WORLD_SIZE": "1",
                "OMP_NUM_THREADS": "3",
                "CUDA_VISIBLE_DEVICES": "7",
                "SECRET_UNRELATED": "x",
            },
        )
        self.assertEqual(env["WORLD_SIZE"], "1")
        self.assertEqual(env["OMP_NUM_THREADS"], "3")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
        self.assertNotIn("SECRET_UNRELATED", env)

    def test_qualified_inference_CPU_defaults_and_compile_limit(self):
        from scripts.site_launch import runtime_environment

        env = runtime_environment("thead", "infer", {"TORCHINDUCTOR_COMPILE_THREADS": "8"})
        self.assertEqual(
            tuple(env[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
            ("4", "4", "1"),
        )
        self.assertEqual(env["TORCHINDUCTOR_COMPILE_THREADS"], "2")

    def test_ascend_original_FP32_defaults_and_caller_override(self):
        from scripts.site_launch import runtime_environment

        for workload, flags, expected in (
            ("train", {}, "auto"),
            ("infer", {}, "on"),
            ("infer", {"FENGWU_FLAGGEMS": "off"}, "auto"),
            ("infer", {"FENGWU_ASCEND_INFER_OPT": "off"}, "auto"),
            ("infer", {"FENGWU_FP32_ACCEL": "off"}, "off"),
        ):
            self.assertEqual(
                runtime_environment("ascend", workload, flags)["FENGWU_FP32_ACCEL"], expected
            )

    def test_all_live_admission_sources_match_release(self):
        import hashlib

        for _workload, root, group in (
            ("train", ROOT / "FengWu_train", "formal_sources"),
            ("infer", ROOT / "FengWu/networks", "source_sha"),
        ):
            for contract in (root / "utils").glob("*_opt/contract.json"):
                data = json.loads(contract.read_text())
                for name, expected in data.get(group, {}).items():
                    with self.subTest(contract=str(contract), source=name):
                        self.assertEqual(
                            hashlib.sha256((root / name).read_bytes()).hexdigest(), expected
                        )

    def test_npu_reanalysis_preserves_failed_trace_and_uses_actual_hardware(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from fengwu_runtime.profilers.ascend import Capture

        payload = [
            {"ph": "M", "name": "process_name", "pid": 2, "args": {"name": "Ascend Hardware"}},
            {
                "ph": "X",
                "name": "kernel",
                "pid": 2,
                "tid": 0,
                "ts": 1,
                "dur": 4,
                "args": {"Task Type": "KERNEL_AICORE"},
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            capture = Capture.__new__(Capture)
            capture.output = Path(tmp)
            capture.path = Path(tmp) / "trace_step8.json"
            capture.path.write_text("[incomplete")
            capture.profile = SimpleNamespace(
                export_chrome_trace=lambda path: Path(path).write_text(json.dumps(payload))
            )
            with patch("fengwu_runtime.profilers.ascend.time.sleep"):
                value = capture.result(65.16)
            self.assertEqual(value["gpu_pure_compute_s"], 4e-6)
            self.assertEqual((Path(tmp) / "trace_step8.json").read_text(), "[incomplete")
            self.assertIn("reexport", value["trace"])
            self.assertIsNotNone(value["reexport"])

    def test_npu_capture_keeps_raw_explicit_path_and_validated_options(self):
        from types import SimpleNamespace

        from fengwu_runtime.profilers.ascend import create_profile

        calls = {}

        def handler(path, **kwargs):
            calls["handler"] = (path, kwargs)
            return lambda _: None

        def profile(**kwargs):
            calls["profile"] = kwargs
            return 42

        api = SimpleNamespace(
            tensorboard_trace_handler=handler,
            profile=profile,
            _ExperimentalConfig=lambda **kw: kw,
            ProfilerActivity=SimpleNamespace(CPU="CPU", NPU="NPU"),
            ProfilerLevel=SimpleNamespace(Level0="Level0"),
            AiCMetrics=SimpleNamespace(AiCoreNone="none"),
        )
        self.assertEqual(create_profile(api, Path("private")), 42)
        self.assertFalse(calls["handler"][1]["analyse_flag"])
        self.assertFalse(calls["handler"][1]["async_mode"])
        self.assertEqual(calls["profile"]["experimental_config"]["profiler_level"], "Level0")
        self.assertFalse(calls["profile"]["record_shapes"])

    def test_legacy_fg_private_state_is_live_not_a_stale_copy(self):
        from fengwu_runtime import flaggems

        old = flaggems._STATUS
        spec = importlib.util.spec_from_file_location(
            "legacy_fg_compat", ROOT / "FengWu_train/utils/flaggems_runtime.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        try:
            flaggems._STATUS = {"state": "pending"}
            self.assertIs(module._STATUS, flaggems._STATUS)
            flaggems._STATUS = {"state": "enabled"}
            self.assertEqual(module._STATUS["state"], "enabled")
        finally:
            flaggems._STATUS = old

    def test_no_profile_instrumentation_in_ordinary_entrypoints(self):
        from scripts.site_launch import runtime_environment

        self.assertNotIn(
            "FENGWU_PROFILE_STEP",
            runtime_environment("metax", "train", {"FENGWU_PROFILE_STEP": "8"}),
        )
        for name in (
            "FengWu_train/train.py",
            "FengWu/networks/run_fengwu.py",
            "fengwu_runtime/timing.py",
        ):
            text = (ROOT / name).read_text(encoding="utf8")
            for forbidden in (
                "StepProfile",
                "SampledTrainingProfile",
                "torch.profiler",
                "hardware_activity_diagnostic",
                "profile.begin",
                "profile.end",
            ):
                with self.subTest(source=name, token=forbidden):
                    self.assertNotIn(forbidden, text)

    def test_native_fallback_denorm(self):
        class Value:
            def __mul__(self, other):
                return self

            def __add__(self, other):
                return 42

        opt = InferenceSession("metax", None)
        self.assertEqual(opt.device_denormalize(Value(), 1, 2), 42)
        self.assertFalse(opt.host_denormalization)

    def test_backend_discovery_does_not_import_torch(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("triton", sys.modules)

    def test_overlay_preserves_qualified_module_name(self):
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "fengwu_probe.py"
            p.write_text("value=123\n")
            finder = SupplementFinder(
                root, {"fengwu_probe.py": hashlib.sha256(p.read_bytes()).hexdigest()}
            )
            spec = finder.find_spec("flag_gems.fengwu_probe")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.assertEqual((mod.__name__, mod.value), ("flag_gems.fengwu_probe", 123))
            self.assertIsNone(finder.find_spec("flag_gems"))
            self.assertIsNone(finder.find_spec("flag_gems.unrelated"))
            p.write_text("value=456\n")
            with self.assertRaises(ImportError):
                finder.find_spec("flag_gems.fengwu_probe")

    def test_all_release_python_parses(self):
        for p in ROOT.rglob("*.py"):
            with self.subTest(path=p.relative_to(ROOT)):
                ast.parse(p.read_text(encoding="utf-8-sig"), filename=str(p))


if __name__ == "__main__":
    unittest.main()
