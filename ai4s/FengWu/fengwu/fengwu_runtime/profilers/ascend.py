"""Bounded NPU capture using the previously qualified explicit-path API.

Keep raw CANN data on export failure. Never mend a truncated JSON or substitute
host/ATen time when hardware parsing fails.
"""

import hashlib
import json
import time
from pathlib import Path

from ..metrics import summarize, trace_activities


def create_profile(api, output):
    handler = api.tensorboard_trace_handler(
        str(Path(output) / "npu_raw"),
        worker_name="fengwu_sample",
        analyse_flag=False,
        async_mode=False,
    )
    if not callable(handler):
        raise RuntimeError("NPU private output handler was not created")
    config = api._ExperimentalConfig(
        profiler_level=api.ProfilerLevel.Level0,
        aic_metrics=api.AiCMetrics.AiCoreNone,
        data_simplification=True,
    )
    return api.profile(
        activities=[api.ProfilerActivity.CPU, api.ProfilerActivity.NPU],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_flops=False,
        experimental_config=config,
        on_trace_ready=handler,
    )


class Capture:
    def __init__(self, runtime, output, step):
        import torch_npu

        self.runtime, self.output = runtime, Path(output)
        self.path = self.output / f"trace_step{step}.json"
        if self.path.exists():
            raise FileExistsError("Never overwrite a captured/failed trace: " + str(self.path))
        self.profile = create_profile(torch_npu.profiler, output)

    def start(self):
        self.runtime.synchronize()  # Independent diagnostic boundary only.
        self.profile.start()

    def stop(self):
        self.runtime.synchronize()
        self.profile.stop()
        self.profile.export_chrome_trace(str(self.path))

    def result(self, effective_tflop):
        original = self.path
        reexport = None
        try:
            payload = json.loads(original.read_text(encoding="utf8"))
        except (OSError, json.JSONDecodeError) as error:
            # CANN raw capture is retained. The installed SDK's first in-process
            # analysis can fail even when that capture is valid (reproduced and
            # successfully re-exported offline). One CPU-only reanalysis, never
            # a second training update, and never edit/overwrite the failed file.
            retry = original.with_name(original.stem + "_reexport.json")
            if retry.exists():
                raise FileExistsError("Do not overwrite an earlier re-export") from error
            time.sleep(2)
            self.profile.export_chrome_trace(str(retry))
            payload = json.loads(retry.read_text(encoding="utf8"))
            reexport = {
                "first_error": str(error),
                "first_trace": str(original),
                "first_trace_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
                "reason": "Bounded CPU SDK reanalysis of retained data; no new device workload",
            }
            self.path = retry
        value = summarize(trace_activities(payload, "ascend"), effective_tflop)
        value.update(
            trace=str(self.path), raw_directory=str(self.output / "npu_raw"), reexport=reexport
        )
        return value
