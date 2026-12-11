"""Hygon integration of the preserved, hardware-qualified BW1000 path.

New hardware does not inherit old compilation admission. Off is an explicit
compatibility path, not a claim of optimized device acceptance.
"""

import os


class Handle:
    def __init__(self, legacy):
        self.legacy = legacy
        self.enabled = True

    def denorm(self, value, stds, means):
        return value * stds + means

    def ready(self):
        legacy = self.legacy
        legacy.formal_graph_count = len(legacy.graphs)
        legacy.formal_hits = dict(legacy.adapter.HITS)
        legacy.formal_tile_hits = dict(legacy.tile_hits)

    def finish(self):
        self.legacy.finish()
        return {
            "state": "enabled",
            "version": self.legacy.__class__.__module__,
            "new_graphs_during_loop": len(self.legacy.graphs) - self.legacy.formal_graph_count,
        }


def configure(model, initial, runtime, flaggems):
    mode = os.environ.get("FENGWU_HCU_INFER_OPT", "auto").lower()
    if mode not in ("auto", "on", "off", "0", "1", "false", "true"):
        raise ValueError("FENGWU_HCU_INFER_OPT must be auto/on/off")
    if mode in ("off", "0", "false"):
        return None
    import torch

    if (
        runtime.platform == "hcu"
        and runtime.available
        and str(torch.cuda.get_device_properties(initial.device).gcnArchName).startswith("gfx938")
    ):
        from .gfx938 import configure as current_configure

        return current_configure(model, initial, runtime, flaggems)
    from .legacy import configure as original_configure

    result = original_configure(model, initial, runtime, flaggems)
    return None if result is None else Handle(result)
