"""Whole-launch training clock, independent of device timing and profilers."""

import os
import time


def training_elapsed(program_total_s, python_start_wall_ns):
    """Use the launch timestamp; direct Python runs fall back to their entry."""
    raw = os.environ.get("FENGWU_TRAIN_START_NS")
    if raw is None:
        return program_total_s, "python_entry_to_completion"
    start = int(raw)
    if not 0 < start <= python_start_wall_ns:
        raise ValueError("Training launch timestamp must precede Python entry")
    elapsed = (time.time_ns() - start) / 1e9
    if elapsed < 0:
        raise ValueError("Training launch clock moved backwards")
    return elapsed, "host_launcher_to_completion"
