"""Prologue markup and lui/addi address rollups for roadmap dumps."""
from __future__ import annotations

from gerald.roadmap import (
    format_prologue_meta,
    is_prologue_insn,
    materialized_addr_note,
    prologue_prefix_len,
)


def test_is_prologue_insn_shapes():
    assert is_prologue_insn("c.addi16sp", "sp, -0x40")
    assert is_prologue_insn("c.addi", "sp, -0x10")
    assert is_prologue_insn("c.swsp", "ra, 0xc(sp)")
    assert is_prologue_insn("c.swsp", "s0, 8(sp)")
    assert is_prologue_insn("c.mv", "s0, a0")
    assert is_prologue_insn("cm.push", "{ra, s0-s1}, -0x20")
    assert not is_prologue_insn("c.li", "a5, 9")
    assert not is_prologue_insn("jal", "0x100")
    assert not is_prologue_insn("c.mv", "a1, a0")  # not into callee-saved


def test_prologue_prefix_and_meta():
    insns = [
        ("c.addi", "sp, -0x10"),
        ("c.swsp", "ra, 0xc(sp)"),
        ("c.swsp", "s0, 8(sp)"),
        ("c.swsp", "s1, 4(sp)"),
        ("c.mv", "s0, a0"),
        ("c.mv", "s1, a1"),
        ("auipc", "ra, 0xfe7f6"),
    ]
    assert prologue_prefix_len(insns) == 6
    meta = format_prologue_meta(insns[:6])
    assert "frame=-0x10" in meta
    assert "saves=ra,s0,s1" in meta


def test_materialized_addr_note_string():
    from unicorn.riscv_const import UC_RISCV_REG_A1

    path = b"/sdcard\x00"
    path_addr = 0x42169b00

    class _Uc:
        def reg_read(self, reg):
            assert reg == UC_RISCV_REG_A1
            return path_addr

        def mem_read(self, addr, n):
            if path_addr <= addr < path_addr + len(path):
                return bytes([path[addr - path_addr]])
            return b"\x00"

    class _Emu:
        def __init__(self):
            self.uc = _Uc()

        def read_cstr(self, addr, maxlen=80):
            out = bytearray()
            for i in range(maxlen):
                b = self.uc.mem_read(addr + i, 1)
                if b == b"\x00":
                    break
                out += b
            return bytes(out)

    note = materialized_addr_note(
        _Emu(), {"a1"}, "addi", "a1, a1, 0x100",
    )
    assert note == '; a1="/sdcard"'


def test_materialized_addr_note_skips_lui_and_small():
    from unicorn.riscv_const import UC_RISCV_REG_A5

    class _Uc:
        def reg_read(self, reg):
            return 9

    class _Emu:
        def __init__(self):
            self.uc = _Uc()

        def read_cstr(self, addr, maxlen=80):
            return None

    # lui is not a completing form
    assert materialized_addr_note(_Emu(), {"a5"}, "c.lui", "a5, 0x42169") == ""
    # small li
    assert materialized_addr_note(_Emu(), {"a5"}, "c.li", "a5, 9") == ""


def test_materialized_addr_note_hex_pointer():
    from unicorn.riscv_const import UC_RISCV_REG_A0

    class _Uc:
        def reg_read(self, reg):
            return 0x4201c260

        def mem_read(self, addr, n):
            return b"\xff"

    class _Emu:
        def __init__(self):
            self.uc = _Uc()

        def read_cstr(self, addr, maxlen=80):
            return b"\xff\xfe"

    note = materialized_addr_note(
        _Emu(), {"a0"}, "addi", "a0, a0, 0x260",
    )
    assert note == "; a0=0x4201c260"
