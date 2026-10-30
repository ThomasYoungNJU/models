"""Compatibility import; implementation is shared by train and forecast."""
from fengwu_runtime.flaggems import *

from fengwu_runtime import flaggems as _implementation


def __getattr__(name):
    """Forward live private state as well as public functions; do not snapshot it."""
    return getattr(_implementation,name)
