"""Registry func trust tiers and junk prune."""
from __future__ import annotations

import json
from pathlib import Path

from gerald.registry import StructRegistry
from gerald.registry_trust import (
    TRUST_HIGH,
    TRUST_JUNK,
    TRUST_MEDIUM,
    classify_func,
    prune_junk,
)
from gerald.roadmap import looks_like_function_entry
from rv_asm import MemUC, c_jr_ra


def _c_mv(rd: str, rs: str) -> bytes:
    abi = {
        "tp": 4, "sp": 2, "a0": 10, "a1": 11, "a3": 13, "a4": 14,
    }
    word = 0x8002 | ((abi[rd] & 0x1F) << 7) | ((abi[rs] & 0x1F) << 2)
    return word.to_bytes(2, "little")


def _c_addi_sp(imm_neg: int = -0x10) -> bytes:
    """Find a c.addi sp, -N encoding Capstone accepts."""
    import struct
    from capstone import Cs, CS_ARCH_RISCV, CS_MODE_RISCV32, CS_MODE_RISCVC

    md = Cs(CS_ARCH_RISCV, CS_MODE_RISCV32 | CS_MODE_RISCVC)
    for word in range(0x10000):
        data = struct.pack("<H", word)
        ins = list(md.disasm(data, 0x1000))
        if not ins or ins[0].mnemonic not in ("c.addi", "c.addi16sp"):
            continue
        if "sp" not in ins[0].op_str:
            continue
        if str(imm_neg) in ins[0].op_str.replace(" ", "") or hex(imm_neg) in ins[0].op_str:
            return data
    # fallback: known c.addi sp, -0x10 = 0x7171 on this toolchain
    return bytes.fromhex("7171")


def test_classify_junk_mv_from_tp():
    blob = _c_mv("a1", "tp") + c_jr_ra() + b"\x00\x00\x00\x00"
    uc = MemUC(0x42001000, blob)
    assert not looks_like_function_entry(uc, 0x42001000)
    t = classify_func(uc, 0x42001000, {"name": "F889"})
    assert t.trust == TRUST_JUNK
    assert "bad-opener" in t.reasons


def test_classify_medium_mv_from_a0():
    blob = _c_mv("a3", "a0") + c_jr_ra() + b"\x00\x00\x00\x00"
    uc = MemUC(0x42001000, blob)
    t = classify_func(uc, 0x42001000, {"name": "F1"})
    assert t.trust == TRUST_MEDIUM


def test_classify_high_frame_and_known_alias():
    blob = _c_addi_sp() + c_jr_ra() + b"\x00\x00\x00\x00"
    uc = MemUC(0x42001000, blob)
    t = classify_func(uc, 0x42001000, {"name": "F2"})
    assert t.trust == TRUST_HIGH
    assert "frame-prologue" in t.reasons

    t2 = classify_func(
        uc, 0x42001000,
        {"name": "F3", "alias": "xTaskCreate", "alias_source": "known",
         "spawn": {"code_arg": "a0"}},
    )
    assert t2.trust == TRUST_HIGH
    assert "spawn-api" in t2.reasons or "alias:known" in t2.reasons


def test_prune_junk_only(tmp_path: Path):
    path = tmp_path / "reg.json"
    path.write_text(json.dumps({
        "counters": {"bss": 0, "heap": 0, "stack": 0, "func": 2, "label": 0},
        "bss": {}, "heap": {}, "stack": {}, "label": {},
        "func": {
            "0x42001000": {"name": "F1", "type": None, "notes": []},
            "0x42002000": {"name": "F2", "type": None, "notes": [],
                           "alias": "keep", "alias_source": "known"},
        },
    }))
    reg = StructRegistry(path)
    from gerald.registry_trust import FuncTrust

    report = [
        FuncTrust(0x42001000, "F1", TRUST_JUNK, ("bad-opener",)),
        FuncTrust(0x42002000, "F2", TRUST_HIGH, ("alias:known",), "keep", "known"),
    ]
    removed = prune_junk(reg, report)
    assert len(removed) == 1 and removed[0].va == 0x42001000
    assert "0x42001000" not in reg.data["func"]
    assert "0x42002000" in reg.data["func"]
