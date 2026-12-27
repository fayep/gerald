"""Ask FEX's own decoder which instructions it would translate (native/fexcheck, linked against FEXCore from
third_party/FEX). FEX decides at startup, from the target's host features, which instruction tables and handlers
exist (AVX, TSX...), so its answer is the one to go by, not a list of extensions kept here.

Build it with native/fexcheck/build.sh; the host features are the target device's 64 hashed feature bits (as
FEXOfflineCompiler's FEX_HOSTFEATURES)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[3] / "build" / "fexcheck"


class FexCheck:
    def __init__(self, image: str, hostfeatures: str, exe: str | os.PathLike = DEFAULT):
        self.image, self.hostfeatures, self.exe = image, hostfeatures, str(exe)
        if not os.access(self.exe, os.X_OK):
            raise FileNotFoundError(f"{self.exe}: build it with native/fexcheck/build.sh")

    def __str__(self):
        return f"fexcheck {self.hostfeatures}"

    def rejected(self, rvas) -> dict[int, str]:
        """rva -> FEX's status (invalid, unimplemented, noexec, ...) for each instruction FEX would not translate."""
        inp = "".join(f"{r:x}\n" for r in sorted(set(rvas)))
        p = subprocess.run([self.exe, self.image], input=inp, capture_output=True, text=True,
                           env=dict(os.environ, FEX_HOSTFEATURES=self.hostfeatures), check=True)
        out = {}
        for line in p.stdout.splitlines():
            a, s = line.split()
            out[int(a, 16)] = s
        return out
