"""Spawn-API registry metadata and roadmap task-entry discovery."""
from __future__ import annotations

from pathlib import Path

from unicorn.riscv_const import UC_RISCV_REG_A0

from gerald.registry import StructRegistry
from gerald.roadmap import (
    maybe_discover_spawn_code,
    spawn_code_arg_for,
    sync_known_spawn_apis,
)


def test_set_spawn_api_persists(tmp_path: Path):
    reg = StructRegistry(tmp_path / "reg.json")
    name = reg.name_func(0x408167c2, note="probe")
    reg.set_spawn_api(name, code_arg="a0")
    meta = reg.get_spawn_api(0x408167c2)
    assert meta == {"code_arg": "a0"}
    data = (tmp_path / "reg.json").read_text()
    assert "spawn" in data
    assert "code in a0" in data


def test_sync_known_spawn_apis_seeds_xtaskcreate(tmp_path: Path):
    from gerald.targets.default import KNOWN_FUNCS

    reg = StructRegistry(tmp_path / "reg.json")
    assert "xTaskCreate" in KNOWN_FUNCS
    assert "xTaskCreatePinnedToCore" in KNOWN_FUNCS
    assert KNOWN_FUNCS["xTaskCreate"].get("spawn_code_arg") == "a0"
    assert KNOWN_FUNCS["xTaskCreatePinnedToCore"].get("spawn_code_arg") == "a0"
    n = sync_known_spawn_apis(reg)
    assert n >= 2
    for name in ("xTaskCreate", "xTaskCreatePinnedToCore"):
        va = KNOWN_FUNCS[name]["va"]
        assert spawn_code_arg_for(va, reg) == "a0"
        assert reg.get_func_alias(va) == name


def test_maybe_discover_spawn_code_pinned_api(tmp_path: Path):
    """Product tasks (epd_dis, …) call xTaskCreatePinnedToCore, not xTaskCreate."""
    from gerald.targets.default import KNOWN_FUNCS

    spawn_va = KNOWN_FUNCS["xTaskCreatePinnedToCore"]["va"]
    task_va = 0x4201c260  # epd_dis entry from IJ_MAIN call site

    class _FakeUc:
        def __init__(self):
            self._regs = {UC_RISCV_REG_A0: task_va}

        def reg_read(self, reg):
            return self._regs[reg]

        def mem_read(self, addr, n):
            if addr == task_va:
                return bytes.fromhex("7171c606")
            return b"\x00" * n

    class _FakeEmu:
        def __init__(self, uc):
            self.uc = uc

    reg = StructRegistry(tmp_path / "reg_pinned.json")
    sync_known_spawn_apis(reg)
    found = maybe_discover_spawn_code(
        _FakeEmu(_FakeUc()), reg, spawn_va, {"a0"},
        [(0x42000000, 0x42200000)],
    )
    assert found == [task_va]


def test_maybe_discover_spawn_code_reads_a0(tmp_path: Path):
    from gerald.targets.default import KNOWN_FUNCS

    spawn_va = KNOWN_FUNCS["xTaskCreate"]["va"]
    task_va = 0x4201a19c  # fileload_task entry from firmware call site

    class _FakeUc:
        def __init__(self):
            self._regs = {UC_RISCV_REG_A0: task_va}

        def reg_read(self, reg):
            return self._regs[reg]

        def mem_read(self, addr, n):
            # Minimal frame prologue so looks_like_function_entry accepts it.
            if addr == task_va:
                return bytes.fromhex("7171c606")
            return b"\x00" * n

    class _FakeEmu:
        def __init__(self, uc):
            self.uc = uc

    reg = StructRegistry(tmp_path / "reg.json")
    sync_known_spawn_apis(reg)
    code_ranges = [(0x42000000, 0x42200000)]
    found = maybe_discover_spawn_code(
        _FakeEmu(_FakeUc()), reg, spawn_va, {"a0"}, code_ranges,
    )
    assert found == [task_va]

    assert maybe_discover_spawn_code(
        _FakeEmu(_FakeUc()), reg, spawn_va, set(), code_ranges,
    ) == []


def test_main_task_in_profile():
    from gerald.targets.default import KNOWN_FUNCS

    assert KNOWN_FUNCS["main_task"]["va"] == 0x4215207c
