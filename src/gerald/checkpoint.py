"""Load a lightweight execution checkpoint for roadmap / strace deep dives.

Cold roadmap walks start with zeroed args and empty RAM, so loads through
object pointers fault or take nonsense arms. A checkpoint supplies the
GPRs (and optional memory patches) as they would be at a real call site.

JSON shape (all ints accept hex strings or numbers)::

    {
      "provenance": {
        "source": "synthetic",
        "note": "packed from play_parse field layout, not a device dump"
      },
      "gp": "0x40821584",
      "regs": {
        "a0": "0x90000f00",
        "a1": "0x90000f80",
        "sp": "0x9000ff00"
      },
      "memory": [
        {"addr": "0x3f800000", "size": "0x1000", "fill": 0},
        {"addr": "0x3f800494", "data_hex": "04000000"}
      ],
      "known": ["a0", "sp", "gp"],
      "stubs": [
        {"addr": "0x4201c7b8", "return": 0}
      ]
    }

`provenance` documents how the checkpoint was obtained and how much to
trust a clean trace against it. `source` is one of:

    synthetic          built by hand/tools from a known layout (low trust)
    hand_reconstructed reverse-engineered from code; not a live dump
    derived            transformed from another checkpoint
    device_snapshot    bytes/regs captured from a real device (high trust)

Optional `note` / `as_of` / `device` carry freeform context. Missing
provenance is treated as `unknown` (low trust) so synthetic scenes never
silently read like hardware captures.

`known` lists GPR names that roadmap should treat as value-faithful
(default: every key in `regs`). Memory is applied after `reset_state`;
unmapped pages are mapped ephemerally. A memory entry may use `size`+
`fill` (region init) and/or `data_hex` / `data` (patch).

`stubs` are call targets to replace with an instant return. Each entry::

    {"addr": "0x4201c7b8", "return": 0}      # set a0 then jr ra
    {"addr": "0x40814cd8"}                   # void: jr ra, leave a0 alone
    {"addr": "0x40813ef0", "return": null}  # same as omitting return

Shorthand: `"stub_return0": ["0x4201c7b8"]` (always a0=0). Stubs belong
in the checkpoint — they are part of the scene (validator success,
FreeRTOS list no-ops), not one-off CLI flags.
"""
from __future__ import annotations

import json
from pathlib import Path

from unicorn import UcError

from gerald.cave import PAGE

# Capstone/ABI names -> applied via CaveEmulator.uc
_REG_NAMES = {
    "ra", "sp", "gp", "tp",
    "t0", "t1", "t2", "t3", "t4", "t5", "t6",
    "s0", "fp", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
    "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7",
}

# How the checkpoint was obtained → default trust for consumers.
PROVENANCE_SOURCES = {
    "synthetic": "low",
    "hand_reconstructed": "medium",
    "derived": "medium",
    "device_snapshot": "high",
    "unknown": "low",
}


def _parse_int(v) -> int:
    if isinstance(v, int):
        return v & 0xFFFFFFFF
    if isinstance(v, str):
        return int(v, 0) & 0xFFFFFFFF
    raise TypeError(f"expected int or hex str, got {type(v)!r}")


def _parse_provenance(raw: dict) -> dict:
    """Normalize provenance; missing → source=unknown (low trust)."""
    prov = raw.get("provenance") or raw.get("source")
    if prov is None:
        return {
            "source": "unknown",
            "trust": "low",
            "note": "no provenance field — treat as low trust",
        }
    if isinstance(prov, str):
        source = prov.strip().lower()
        note = ""
        extra: dict = {}
    elif isinstance(prov, dict):
        source = str(prov.get("source") or prov.get("kind") or "unknown").strip().lower()
        note = str(prov.get("note") or "")
        extra = {
            k: prov[k]
            for k in ("as_of", "device", "captured_by", "parent")
            if k in prov
        }
    else:
        raise ValueError("provenance must be a string or object")
    if source not in PROVENANCE_SOURCES:
        raise ValueError(
            f"unknown provenance.source {source!r}; "
            f"expected one of {sorted(PROVENANCE_SOURCES)}"
        )
    out = {
        "source": source,
        "trust": PROVENANCE_SOURCES[source],
        "note": note,
    }
    out.update(extra)
    return out


def format_provenance(ckpt: dict) -> str:
    """One-line summary for strace/roadmap banners."""
    p = ckpt.get("provenance") or _parse_provenance({})
    line = f"provenance: source={p['source']} trust={p['trust']}"
    if p.get("note"):
        line += f" — {p['note']}"
    return line


def load_checkpoint(path: str | Path) -> dict:
    """Load and normalize a checkpoint file."""
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError("checkpoint root must be a JSON object")

    out: dict = {
        "regs": {},
        "memory": [],
        "known": [],
        "stubs": [],
        "provenance": _parse_provenance(raw),
        "_path": str(path),
    }
    if "gp" in raw:
        out["gp"] = _parse_int(raw["gp"])
    for name, val in (raw.get("regs") or {}).items():
        key = str(name).lower()
        if key == "fp":
            key = "s0"
        if key not in _REG_NAMES:
            raise ValueError(f"unknown register in checkpoint: {name!r}")
        out["regs"][key] = _parse_int(val)
    for item in raw.get("memory") or []:
        addr = _parse_int(item["addr"])
        if "size" in item:
            size = _parse_int(item["size"])
            fill = _parse_int(item.get("fill", 0)) & 0xFF
            out["memory"].append((addr, bytes([fill]) * size))
        if "data_hex" in item:
            data = bytes.fromhex(item["data_hex"].replace(" ", ""))
            out["memory"].append((addr, data))
        elif "data" in item:
            out["memory"].append((addr, bytes(item["data"])))
        elif "size" not in item:
            raise ValueError(
                f"memory entry at {hex(addr)} needs size, data_hex, or data"
            )
    if "known" in raw:
        out["known"] = [str(n).lower().replace("fp", "s0") for n in raw["known"]]
    else:
        out["known"] = sorted(out["regs"])

    # stubs: list[(addr, ret|None)] — None means void (do not touch a0)
    stubs: list[tuple[int, int | None]] = []
    for item in raw.get("stubs") or []:
        if isinstance(item, (int, str)):
            stubs.append((_parse_int(item), None))
        else:
            addr = _parse_int(item["addr"])
            if "return" not in item or item["return"] is None:
                stubs.append((addr, None))
            else:
                stubs.append((addr, _parse_int(item["return"])))
    for addr in raw.get("stub_return0") or []:
        stubs.append((_parse_int(addr), 0))
    by_addr = {a: r for a, r in stubs}
    out["stubs"] = [(a, by_addr[a]) for a in sorted(by_addr)]
    return out


def install_checkpoint_stubs(emu, ckpt: dict, *, echo: bool = True) -> int:
    """Install checkpoint `stubs` as instant returns. Returns count installed."""
    from unicorn.riscv_const import UC_RISCV_REG_A0, UC_RISCV_REG_PC, UC_RISCV_REG_RA

    n = 0
    for addr, ret in ckpt.get("stubs") or []:
        def _handler(e, _ret=ret):
            if _ret is not None:
                e.uc.reg_write(UC_RISCV_REG_A0, _ret & 0xFFFFFFFF)
            e.uc.reg_write(UC_RISCV_REG_PC, e.uc.reg_read(UC_RISCV_REG_RA))
        emu.stub(addr, _handler)
        if echo:
            if ret is None:
                print(f"[stub] 0x{addr:x} -> void return")
            else:
                print(f"[stub] 0x{addr:x} -> return {ret}")
        n += 1
    return n


def apply_checkpoint(emu, ckpt: dict) -> set[str]:
    """Apply regs + memory onto emu (after reset_state). Returns known reg names.

    Does not install stubs — call install_checkpoint_stubs() separately so
    callers can order them relative to ROM/heap stub setup.
    """
    from unicorn.riscv_const import (
        UC_RISCV_REG_A0, UC_RISCV_REG_A1, UC_RISCV_REG_A2, UC_RISCV_REG_A3,
        UC_RISCV_REG_A4, UC_RISCV_REG_A5, UC_RISCV_REG_A6, UC_RISCV_REG_A7,
        UC_RISCV_REG_GP, UC_RISCV_REG_RA, UC_RISCV_REG_SP, UC_RISCV_REG_TP,
        UC_RISCV_REG_T0, UC_RISCV_REG_T1, UC_RISCV_REG_T2, UC_RISCV_REG_T3,
        UC_RISCV_REG_T4, UC_RISCV_REG_T5, UC_RISCV_REG_T6,
        UC_RISCV_REG_S0, UC_RISCV_REG_S1, UC_RISCV_REG_S2, UC_RISCV_REG_S3,
        UC_RISCV_REG_S4, UC_RISCV_REG_S5, UC_RISCV_REG_S6, UC_RISCV_REG_S7,
        UC_RISCV_REG_S8, UC_RISCV_REG_S9, UC_RISCV_REG_S10, UC_RISCV_REG_S11,
    )

    reg_map = {
        "ra": UC_RISCV_REG_RA, "sp": UC_RISCV_REG_SP, "gp": UC_RISCV_REG_GP, "tp": UC_RISCV_REG_TP,
        "t0": UC_RISCV_REG_T0, "t1": UC_RISCV_REG_T1, "t2": UC_RISCV_REG_T2,
        "s0": UC_RISCV_REG_S0, "fp": UC_RISCV_REG_S0, "s1": UC_RISCV_REG_S1,
        "a0": UC_RISCV_REG_A0, "a1": UC_RISCV_REG_A1, "a2": UC_RISCV_REG_A2, "a3": UC_RISCV_REG_A3,
        "a4": UC_RISCV_REG_A4, "a5": UC_RISCV_REG_A5, "a6": UC_RISCV_REG_A6, "a7": UC_RISCV_REG_A7,
        "s2": UC_RISCV_REG_S2, "s3": UC_RISCV_REG_S3, "s4": UC_RISCV_REG_S4, "s5": UC_RISCV_REG_S5,
        "s6": UC_RISCV_REG_S6, "s7": UC_RISCV_REG_S7, "s8": UC_RISCV_REG_S8, "s9": UC_RISCV_REG_S9,
        "s10": UC_RISCV_REG_S10, "s11": UC_RISCV_REG_S11,
        "t3": UC_RISCV_REG_T3, "t4": UC_RISCV_REG_T4, "t5": UC_RISCV_REG_T5, "t6": UC_RISCV_REG_T6,
    }

    uc = emu.uc
    if "gp" in ckpt:
        uc.reg_write(UC_RISCV_REG_GP, ckpt["gp"])

    for name, val in ckpt.get("regs", {}).items():
        uc.reg_write(reg_map[name], val)

    for addr, data in ckpt.get("memory", []):
        page = addr & ~(PAGE - 1)
        end = addr + len(data)
        while page < end:
            if not emu.map_ephemeral(page, b"\x00" * PAGE):
                raise RuntimeError(f"checkpoint cannot map page {hex(page)} for {hex(addr)}")
            page += PAGE
        try:
            uc.mem_write(addr, data)
        except UcError as e:
            raise RuntimeError(f"checkpoint memory write failed at {hex(addr)}: {e}") from e

    known = set(ckpt.get("known") or [])
    known.add("sp")
    if uc.reg_read(UC_RISCV_REG_GP) != 0:
        known.add("gp")
    return known
