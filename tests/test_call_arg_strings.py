"""Call-site C-string annotations on trusted a0..a3."""
from __future__ import annotations

from gerald.roadmap import (
    _format_cstr_for_comment,
    _looks_like_annotatable_cstr,
    format_call_arg_strings,
)


def test_looks_like_annotatable_cstr():
    assert _looks_like_annotatable_cstr(b"/sdcard")
    assert _looks_like_annotatable_cstr(b"r")
    assert _looks_like_annotatable_cstr(b"Initializing SD card")
    assert not _looks_like_annotatable_cstr(b"")
    assert not _looks_like_annotatable_cstr(b"has\x00nul")  # embedded NUL won't appear from read_cstr
    assert not _looks_like_annotatable_cstr(b"bad\nline")
    assert not _looks_like_annotatable_cstr(b"x" * 80)  # no NUL within maxlen


def test_format_cstr_for_comment():
    assert _format_cstr_for_comment("r") == '"r"'
    assert _format_cstr_for_comment('say "hi"') == '"say \\"hi\\""'
    assert _format_cstr_for_comment("a\\b") == '"a\\\\b"'
    long = "x" * 60
    out = _format_cstr_for_comment(long)
    assert out.startswith('"') and out.endswith('"')
    assert "..." in out
    assert len(out) < 60


def test_format_call_arg_strings_known_regs_only():
    from unicorn.riscv_const import UC_RISCV_REG_A0, UC_RISCV_REG_A1

    path = b"/sdcard\x00"
    mode = b"r\x00"
    path_addr = 0x3C110000
    mode_addr = 0x3C110100

    class _Uc:
        def reg_read(self, reg):
            if reg == UC_RISCV_REG_A0:
                return path_addr
            if reg == UC_RISCV_REG_A1:
                return mode_addr
            return 0

        def mem_read(self, addr, n):
            blob = {path_addr: path, mode_addr: mode}
            for base, data in blob.items():
                if base <= addr < base + len(data):
                    return bytes([data[addr - base]])
            return b"\x00"

    class _Emu:
        def __init__(self):
            self.uc = _Uc()

        def read_cstr(self, addr, maxlen=80):
            if addr == 0:
                return None
            out = bytearray()
            for i in range(maxlen):
                b = self.uc.mem_read(addr + i, 1)
                if b == b"\x00":
                    break
                out += b
            return bytes(out)

    emu = _Emu()
    assert format_call_arg_strings(emu, known_vals=set()) == ""
    assert format_call_arg_strings(emu, known_vals={"a0"}) == ' [a0="/sdcard"]'
    assert (
        format_call_arg_strings(emu, known_vals={"a0", "a1"})
        == ' [a0="/sdcard", a1="r"]'
    )
    # Unknown a0: ignore even if register happens to hold a pointer.
    assert format_call_arg_strings(emu, known_vals={"a1"}) == ' [a1="r"]'


def test_format_call_arg_strings_skips_non_strings():
    from unicorn.riscv_const import UC_RISCV_REG_A0

    class _Uc:
        def reg_read(self, reg):
            assert reg == UC_RISCV_REG_A0
            return 0x3C120000

        def mem_read(self, addr, n):
            # Binary garbage, not a C string.
            return bytes([0xFF])

    class _Emu:
        def __init__(self):
            self.uc = _Uc()

        def read_cstr(self, addr, maxlen=80):
            return b"\xff\xfe\xfd"

    assert format_call_arg_strings(_Emu(), known_vals={"a0"}) == ""
