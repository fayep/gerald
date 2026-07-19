"""Optional firmware-specific profiles (addresses, gp, known funcs).

Gerald's core is blob-agnostic. A *target* carries the constants that
only make sense for one image — `default` is the active profile.
"""
from __future__ import annotations

from importlib import import_module


def load_target(name: str = "default"):
    """Load `gerald.targets.<name>`."""
    return import_module(f"gerald.targets.{name}")
