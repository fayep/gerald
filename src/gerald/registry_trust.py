"""Trust signal for registry `func` entries — what is safe to keep vs prune.

Roadmap can invent F-entries from bad jalr/knob targets. After tightening
`looks_like_function_entry`, many of those fail the opener check and will
not be preseeded again — but they still clutter the registry. This module
classifies every func VA against the live image:

  high   — profile/ROM/known alias, spawn API, or a real frame prologue
  medium — passes current entry heuristic (leaf mv-from-a0, lui, …) but
           no frame setup; usually real, sometimes thin wrappers
  junk   — fails the entry heuristic (e.g. F889 `c.mv a1, tp`); safe prune

`gerald registry-audit` prints a summary; `--prune-junk` deletes junk keys.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from gerald.cave import CaveEmulator
from gerald.registry import StructRegistry
from gerald.roadmap import looks_like_frame_prologue, looks_like_function_entry
from gerald.rom_symbols import is_rom_addr, rom_symbol_name


TRUST_HIGH = "high"
TRUST_MEDIUM = "medium"
TRUST_JUNK = "junk"


@dataclass(frozen=True)
class FuncTrust:
    va: int
    name: str
    trust: str
    reasons: tuple[str, ...]
    alias: str | None = None
    alias_source: str | None = None


def classify_func(uc, va: int, entry: dict) -> FuncTrust:
    """Score one func registry entry against the mapped image at `uc`."""
    name = str(entry.get("name") or "?")
    alias = entry.get("alias")
    alias_src = entry.get("alias_source")
    reasons: list[str] = []

    if is_rom_addr(va) or rom_symbol_name(va):
        reasons.append("rom")
        return FuncTrust(va, name, TRUST_HIGH, tuple(reasons), alias, alias_src)

    if isinstance(entry.get("spawn"), dict) and entry["spawn"].get("code_arg"):
        reasons.append("spawn-api")
        return FuncTrust(va, name, TRUST_HIGH, tuple(reasons), alias, alias_src)

    if alias_src in ("rom", "known"):
        reasons.append(f"alias:{alias_src}")
        return FuncTrust(va, name, TRUST_HIGH, tuple(reasons), alias, alias_src)

    try:
        frame = looks_like_frame_prologue(uc, va)
        entry_ok = looks_like_function_entry(uc, va)
    except Exception as e:
        reasons.append(f"unreadable:{e}")
        return FuncTrust(va, name, TRUST_JUNK, tuple(reasons), alias, alias_src)

    if frame:
        reasons.append("frame-prologue")
        if alias_src == "logtag":
            reasons.append("alias:logtag")
        return FuncTrust(va, name, TRUST_HIGH, tuple(reasons), alias, alias_src)

    if entry_ok:
        reasons.append("entry-heuristic")
        if alias_src == "logtag":
            reasons.append("alias:logtag")
            return FuncTrust(va, name, TRUST_HIGH, tuple(reasons), alias, alias_src)
        return FuncTrust(va, name, TRUST_MEDIUM, tuple(reasons), alias, alias_src)

    reasons.append("bad-opener")
    return FuncTrust(va, name, TRUST_JUNK, tuple(reasons), alias, alias_src)


def audit_funcs(
    registry: StructRegistry,
    firmware: str = "firmware.bin",
    chip: str = "esp32c5",
) -> list[FuncTrust]:
    """Classify every func entry; sorted by VA."""
    emu = CaveEmulator(firmware, chip=chip)
    out: list[FuncTrust] = []
    for key, entry in registry.data.get("func", {}).items():
        try:
            va = int(key, 16) & 0xFFFFFFFF
        except ValueError:
            continue
        out.append(classify_func(emu.uc, va, entry))
    out.sort(key=lambda t: (t.trust != TRUST_JUNK, t.trust != TRUST_MEDIUM, t.va))
    return out


def prune_junk(registry: StructRegistry, report: list[FuncTrust]) -> list[FuncTrust]:
    """Remove junk func keys from the registry. Returns what was removed."""
    removed: list[FuncTrust] = []
    table = registry.data.get("func", {})
    for t in report:
        if t.trust != TRUST_JUNK:
            continue
        key = hex(t.va)
        if key in table:
            del table[key]
            removed.append(t)
    if removed:
        registry._save()
    return removed


def format_audit(report: list[FuncTrust], *, show: str = "all") -> str:
    """Human-readable audit. `show` is all|junk|medium|high."""
    counts = {TRUST_HIGH: 0, TRUST_MEDIUM: 0, TRUST_JUNK: 0}
    for t in report:
        counts[t.trust] = counts.get(t.trust, 0) + 1
    lines = [
        f"func trust: {counts[TRUST_HIGH]} high, "
        f"{counts[TRUST_MEDIUM]} medium, {counts[TRUST_JUNK]} junk "
        f"(of {len(report)})",
        "  high   = frame prologue / known|rom alias / spawn API",
        "  medium = weak entry heuristic only (usually keep)",
        "  junk   = fails entry heuristic — safe to --prune-junk",
        "  note: roadmap --preseed already skips junk openers",
    ]
    want = {TRUST_HIGH, TRUST_MEDIUM, TRUST_JUNK} if show == "all" else {show}
    for t in report:
        if t.trust not in want:
            continue
        alias = f"({t.alias})" if t.alias else ""
        why = ",".join(t.reasons)
        lines.append(f"  {t.trust:6} {t.name}{alias}@{hex(t.va)}  [{why}]")
    return "\n".join(lines)
