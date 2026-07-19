"""gerald — map a firmware blob.

Named after Gerald of Wales (Giraldus Cambrensis).
"""
from __future__ import annotations

__version__ = "0.1.0"


def main() -> None:
    from gerald.cli import main as cli_main

    cli_main()
