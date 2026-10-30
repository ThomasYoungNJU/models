"""Versioned project supplement to the installed vendor FlagGems distribution.

Importing this package is CPU-only. Vendor modules are selected explicitly and
loaded under their original ``flag_gems.*`` names, preserving registration and
relative imports. No pip installation or dependency/source modification occurs.
"""

from fengwu_version import VERSION

from .loader import activate

__all__ = ["VERSION", "activate"]
