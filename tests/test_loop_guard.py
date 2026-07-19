"""Regression tests for loop_guard.classify / frame-scoped back-edge detection.

Catches the bugs that previously needed a human reading firmware.s:
  - Capstone beqz/bnez/c.beqz/c.bnez pseudo-mnemonics unrecognized
  - labels registered on the branch source instead of the destination
  - unconditional j/c.j treated as having a real fallthrough alternative
  - shared-helper reuse flagged as a loop when seen-sets were global
"""
from __future__ import annotations

from pathlib import Path

import pytest
from unicorn import Uc, UC_ARCH_RISCV, UC_MODE_RISCV32
from unicorn.riscv_const import UC_RISCV_REG_RA

from gerald.loop_guard import LoopDetected, classify, install
from gerald.registry import StructRegistry

from rv_asm import (
    MemUC,
    beqz,
    bnez,
    c_beqz,
    c_j,
    c_jr_ra,
    c_li,
    j,
    jal_ra,
)


BASE = 0x10000


def test_classify_beqz_bnez_targets_destination():
    blob = beqz(10, 0x10) + bytes(0x20)
    edge = classify(MemUC(BASE, blob), BASE)
    assert edge.is_loop_closing and edge.is_conditional
    assert edge.target == BASE + 0x10

    blob = bnez(11, 0x20) + bytes(0x30)
    edge = classify(MemUC(BASE, blob), BASE)
    assert edge.is_loop_closing and edge.is_conditional
    assert edge.target == BASE + 0x20


def test_classify_c_beqz_recognized():
    blob = c_beqz(2, 0x10) + bytes(0x20)  # a0 = x10 → rs1p 2
    edge = classify(MemUC(BASE, blob), BASE)
    assert edge.is_loop_closing and edge.is_conditional
    assert edge.target == BASE + 0x10


def test_classify_unconditional_j_has_no_fallthrough_flag():
    blob = j(0x40) + bytes(0x50)
    edge = classify(MemUC(BASE, blob), BASE)
    assert edge.is_loop_closing
    assert not edge.is_conditional, "unconditional jump must not invent a fallthrough arm"
    assert edge.target == BASE + 0x40


def test_classify_c_j_unconditional():
    blob = c_j(0x20) + bytes(0x30)
    edge = classify(MemUC(BASE, blob), BASE)
    assert edge.is_loop_closing
    assert not edge.is_conditional
    assert edge.target == BASE + 0x20


def test_classify_jal_ra_is_call_not_loop():
    blob = jal_ra(0x80) + bytes(0x90)
    edge = classify(MemUC(BASE, blob), BASE)
    assert edge.is_call
    assert not edge.is_loop_closing


def test_classify_jal_x0_is_unconditional_jump():
    edge = classify(MemUC(BASE, j(0x30)), BASE)
    assert edge.is_loop_closing and not edge.is_conditional and not edge.is_call


def test_name_label_uses_destination_not_source(tmp_path: Path):
    reg = StructRegistry(tmp_path / "reg.json")
    target = BASE + 0x40
    name = reg.name_label(target, note=f"branch/loop target (edge at 0x{BASE:x})")
    assert reg.data["label"][hex(target)]["name"] == name
    assert hex(BASE) not in reg.data["label"]


def test_frame_scope_helper_reuse_is_not_a_loop(tmp_path: Path):
    """Second call into a shared helper must not trip on the helper's branch.

    Layout::

        entry:          # BASE+0
          c.li a0, 0
          jal  helper
          c.li a0, 0
          jal  helper
          c.j  entry    # real back-edge — should LoopDetect here
        helper:         # BASE+0x20
          beqz a0, +4   # → done (taken; a0==0)
        done:
          c.jr ra
    """
    helper = BASE + 0x20
    done = BASE + 0x24

    code = bytearray(0x40)
    code[0:2] = c_li(10, 0)
    code[2:6] = jal_ra(helper - (BASE + 2))
    code[6:8] = c_li(10, 0)
    code[8:12] = jal_ra(helper - (BASE + 8))
    code[12:14] = c_j(BASE - (BASE + 12))  # imm -12
    code[0x20:0x24] = beqz(10, done - helper)
    code[0x24:0x26] = c_jr_ra()

    uc = Uc(UC_ARCH_RISCV, UC_MODE_RISCV32)
    uc.mem_map(BASE, 0x1000)
    uc.mem_write(BASE, bytes(code))
    sen = 0x9F000000
    uc.mem_map(sen, 0x1000)
    uc.mem_write(sen, b"\x00" * 0x1000)

    class Emu:
        def __init__(self):
            self.uc = uc

    reg = StructRegistry(tmp_path / "r.json")
    install(Emu(), registry=reg)

    uc.reg_write(UC_RISCV_REG_RA, sen)
    with pytest.raises(LoopDetected) as exc:
        uc.emu_start(BASE, 0, count=200)

    assert exc.value.target == BASE
    assert exc.value.edge_address == BASE + 12
    assert hex(BASE) in reg.data["label"]
    assert hex(BASE + 12) not in reg.data["label"]


def test_unconditional_back_edge_api_contract():
    edge = classify(MemUC(BASE, j(0) + bytes(8)), BASE)
    assert edge.is_loop_closing and not edge.is_conditional
