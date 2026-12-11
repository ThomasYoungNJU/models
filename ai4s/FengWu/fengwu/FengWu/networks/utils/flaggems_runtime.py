"""Compatibility import; implementation is shared by train and forecast."""

from fengwu_runtime import flaggems as _implementation
from fengwu_runtime.flaggems import *  # noqa: F403 - legacy module re-exports the shared API


def __getattr__(name):
    """Forward live private state as well as public functions; do not snapshot it."""
    return getattr(_implementation, name)
