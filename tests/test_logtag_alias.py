"""Automatic function aliases from esp_log_write tags."""
from __future__ import annotations

from pathlib import Path

from gerald.registry import StructRegistry
from gerald.roadmap import _looks_like_log_tag, maybe_alias_caller_from_esp_log


def test_looks_like_log_tag():
    assert _looks_like_log_tag("SD")
    assert _looks_like_log_tag("IJ_MAIN")
    assert _looks_like_log_tag("mqtt_app")
    assert not _looks_like_log_tag("a")  # too short
    assert not _looks_like_log_tag("run_mode: %d")
    assert not _looks_like_log_tag("/sdcard")
    assert not _looks_like_log_tag("has space")


def test_set_func_alias_priority(tmp_path: Path):
    reg = StructRegistry(tmp_path / "reg.json")
    name = reg.name_func(0x42001000)
    assert reg.set_func_alias(name, "IJ_MAIN", source="logtag")
    assert reg.get_func_alias(0x42001000) == "IJ_MAIN"
    # First logtag wins
    assert not reg.set_func_alias(name, "OTHER", source="logtag")
    assert reg.get_func_alias(0x42001000) == "IJ_MAIN"
    # known upgrades logtag
    assert reg.set_func_alias(name, "sd_init", source="known")
    assert reg.get_func_alias(0x42001000) == "sd_init"
    # logtag cannot demote known
    assert not reg.set_func_alias(name, "IJ_MAIN", source="logtag")
    assert reg.get_func_alias(0x42001000) == "sd_init"


def test_maybe_alias_from_esp_log_reads_a1(tmp_path: Path):
    """Smoke the adoption helper against a tiny fake emu."""
    from gerald.targets.default import KNOWN_FUNCS

    log_va = KNOWN_FUNCS["esp_log_write"]["va"]

    class _FakeUc:
        def __init__(self, regs, mem):
            self._regs = regs
            self._mem = mem

        def reg_read(self, reg):
            return self._regs[reg]

        def mem_read(self, addr, n):
            return self._mem[addr: addr + n]

    class _FakeEmu:
        def __init__(self, uc):
            self.uc = uc

        def read_cstr(self, addr, maxlen=40):
            if addr == 0:
                return None
            out = bytearray()
            for i in range(maxlen):
                b = self.uc.mem_read(addr + i, 1)
                if b == b"\x00":
                    break
                out += b
            return bytes(out)

    from unicorn.riscv_const import UC_RISCV_REG_A1

    tag = b"SD\x00"
    tag_addr = 0x42169754
    mem = bytearray(0x42169754 + 8)
    mem[tag_addr: tag_addr + len(tag)] = tag
    # Pad so slicing works from 0
    # Actually mem_read uses absolute addr as index — need sparse or offset map

    class _MapMem:
        def __init__(self):
            self.d = {tag_addr + i: bytes([tag[i]]) for i in range(len(tag))}

        def __getitem__(self, sl):
            if isinstance(sl, slice):
                return b"".join(self.d.get(i, b"\x00") for i in range(sl.start, sl.stop))
            return self.d.get(sl, b"\x00")

    class _Uc2:
        def reg_read(self, reg):
            assert reg == UC_RISCV_REG_A1
            return tag_addr

        def mem_read(self, addr, n):
            if addr == tag_addr and n == 1:
                return b"S"
            if addr == tag_addr + 1 and n == 1:
                return b"D"
            if addr == tag_addr + 2 and n == 1:
                return b"\x00"
            return b"\x00"

    reg = StructRegistry(tmp_path / "reg2.json")
    emu = _FakeEmu(_Uc2())
    caller = 0x4202308a
    got = maybe_alias_caller_from_esp_log(
        emu, reg, caller, log_va, known_vals={"a1"},
    )
    assert got == "SD"
    assert reg.get_func_alias(caller) == "SD"
    # Without known a1, refuse
    reg2 = StructRegistry(tmp_path / "reg3.json")
    assert maybe_alias_caller_from_esp_log(
        emu, reg2, 0x42023090, log_va, known_vals=set(),
    ) is None
