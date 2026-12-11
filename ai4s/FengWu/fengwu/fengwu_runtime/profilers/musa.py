"""Use the already-validated concurrent MUPTI activity collector, not Events."""

import ctypes
import hashlib
import subprocess
from pathlib import Path

from .musa_analyzer import analyze


class Capture:
    def __init__(self, output):
        self.output = Path(output)
        source = Path(__file__).with_name("musa_activity.cpp")
        self.library_path = self.output / (
            "musa_activity_" + hashlib.sha256(source.read_bytes()).hexdigest()[:12] + ".so"
        )
        if not self.library_path.exists():
            command = [
                "g++",
                "-shared",
                "-fPIC",
                "-O2",
                "-std=c++17",
                "-pthread",
                str(source),
                "-I/usr/local/musa/include",
                "-L/usr/local/musa/lib",
                "-Wl,-rpath,/usr/local/musa/lib",
                "-lmupti",
                "-lmusa",
                "-o",
                str(self.library_path),
            ]
            q = subprocess.run(command, capture_output=True, text=True, timeout=90)
            (self.output / "musa_profiler_build.log").write_text(
                q.stdout + "\n" + q.stderr, encoding="utf8"
            )
            q.check_returncode()
        self.api = ctypes.CDLL(str(self.library_path))
        self.api.trace_start.argtypes = [ctypes.c_char_p]
        self.path = self.output / "musa_activity.jsonl"

    def start(self):
        if self.api.trace_start(str(self.path).encode()) != 0:
            raise RuntimeError("MUPTI activity collector did not start")

    def stop(self):
        # Diagnostic-only synchronization drains the captured asynchronous work.
        import torch

        torch.musa.synchronize()
        if self.api.trace_stop() != 0:
            raise RuntimeError("MUPTI collector reported dropped records/errors")

    def result(self, effective_tflop):
        data = analyze(self.path)
        return {
            "state": "captured_sample",
            "gpu_pure_compute_s": data["device_union_excluding_H2D_D2H_s"],
            "activity_sum_s": data["compute_leaf_sum_s"],
            "trace": str(self.path),
            "scope": "one captured batch; concurrent kernels + memcpy + memset, remove only H2D/D2H; all UNMATCHED retained",
            "effective_tflop": effective_tflop,
            "theoretical_mfu_percent": None,
            "record_count": data["record_count"],
            "devices": data["devices"],
            "collector_summary": data["summary"],
        }
