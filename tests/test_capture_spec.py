"""CaptureSpec Stages 1–3: address policy, gaps from permanent stubs, JSON round-trip."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from gerald.capture_spec import (
    CaptureSpec,
    CoverageGap,
    MemRange,
    _merge_ranges,
    _rank_and_trim,
)
from gerald.targets.default import PERMANENT_STUBS

ROOT = Path(__file__).resolve().parents[1]
PLAY_CKPT = ROOT / "examples" / "fileload_play_checkpoint.json"
FIRMWARE = ROOT / "firmware.bin"
# fileload_dispatch — same entry used for the play strace scene
FILELOAD_DISPATCH = 0x42025eaa


pytestmark = pytest.mark.skipif(
    not FIRMWARE.is_file(),
    reason="firmware.bin not present (gitignored blob)",
)


def test_permanent_stubs_taxonomy():
    kinds = {info["kind"] for info in PERMANENT_STUBS.values()}
    assert "heap" in kinds
    assert "rtos" in kinds
    assert "lock" in kinds
    assert "hw" in kinds
    heap_vas = [va for va, i in PERMANENT_STUBS.items() if i["kind"] == "heap"]
    assert len(heap_vas) >= 2


def test_merge_and_budget():
    # All in DRAM so ranking is size-only after the write/RAM preference.
    ranges = [
        MemRange(0x40801000, 0x10, "memcpy dest", "memcpy"),
        MemRange(0x40801008, 0x20, "memset dest", "memset"),
        MemRange(0x40802000, 0x100, "memcpy dest", "memcpy"),
    ]
    merged = _merge_ranges(ranges)
    assert len(merged) == 2
    assert merged[0].addr == 0x40801000
    assert merged[0].size == 0x28
    trimmed = _rank_and_trim(merged, budget=0x100)
    assert len(trimmed) == 1
    assert trimmed[0].addr == 0x40802000


def test_rank_drops_incidental_rodata_sources():
    """Big IROM/rodata reads must not crowd out small live DRAM writes."""
    ranges = [
        MemRange(0x4216b1ce, 0xd0, "memmove source", "memmove"),
        MemRange(0x40828a50, 0x8, "memset dest", "memset"),
        MemRange(0x40828ab8, 0x8, "memset dest", "memset"),
        MemRange(0x40828b20, 0x8, "memset dest", "memset"),
    ]
    trimmed = _rank_and_trim(ranges, budget=0x1800)
    assert {m.addr for m in trimmed} == {0x40828a50, 0x40828ab8, 0x40828b20}
    # Even alone, flash-resident sources are not worth a capture slot.
    assert _rank_and_trim(ranges[:1], budget=0x1800) == []


def test_addr_policy_stack_and_heap_are_gaps():
    spec = CaptureSpec(entry_va=0x1)
    spec._segments = [(0x42000000, 0x42100000)]
    spec.note_access(0x9000ff00, 0x40, reason="stack", source="memcpy")
    spec.note_access(0x91000100, 0x20, reason="heap", source="memcpy")
    spec.note_access(0x42001000, 0x10, reason="fw", source="memcpy")
    assert len(spec.memory) == 1
    assert spec.memory[0].addr == 0x42001000
    kinds = {g.kind for g in spec.coverage_gaps}
    assert "stack_scratch" in kinds
    assert "heap" in kinds


def test_bss_beyond_image_segment_is_capturable():
    """Runtime .bss past the last flashed DRAM bytes is real device RAM."""
    from gerald.targets.default import DEVICE_RAM_RANGES

    spec = CaptureSpec(entry_va=0x1)
    # Image ends before BSS; DEVICE_RAM_RANGES covers the gap.
    spec._segments = [(0x40800000, 0x40825180), *DEVICE_RAM_RANGES]
    for addr in (0x40828a50, 0x40828ab8, 0x40828b20):
        spec.note_access(addr, 0x8, reason="fileload scratch", source="memset")
    assert len(spec.memory) == 3
    assert not any(g.kind == "non_firmware" for g in spec.coverage_gaps)
    assert all(m.addr in (0x40828a50, 0x40828ab8, 0x40828b20) for m in spec.memory)


def test_to_json_round_trip():
    spec = CaptureSpec(
        entry_va=FILELOAD_DISPATCH,
        regs=["a0", "sp"],
        memory=[MemRange(0x408271e0, 0x100, "bss", "memcpy")],
        coverage_gaps=[CoverageGap("rtos", "stub", "pc=0x40813ef0")],
        provenance={"source": "synthetic"},
    )
    data = json.loads(spec.to_json())
    assert data["entry_va"] == hex(FILELOAD_DISPATCH)
    assert data["regs"] == ["a0", "sp"]
    assert data["memory"][0]["addr"] == "0x408271e0"
    assert data["coverage_gaps"][0]["kind"] == "rtos"
    assert data["provenance"]["source"] == "synthetic"


def test_from_strace_play_checkpoint():
    assert PLAY_CKPT.is_file()
    spec = CaptureSpec.from_strace_run(
        FILELOAD_DISPATCH,
        checkpoint=str(PLAY_CKPT),
        firmware=str(FIRMWARE),
        max_insns=300_000,
        echo=False,
    )
    # Seeded from checkpoint known (+ maybe registry)
    assert "a0" in spec.regs
    assert "sp" in spec.regs

    # Emulator stack/heap fiction must never appear as capturable MemRanges.
    for m in spec.memory:
        assert (m.addr & 0xFF000000) != 0x90000000
        assert (m.addr & 0xFF000000) != 0x91000000
        assert spec.addr_in_firmware(m.addr, m.size)

    # Runtime .bss scratch buffers (past last image segment) must be MemRanges,
    # not misfiled as non_firmware gaps.
    mem_addrs = {m.addr for m in spec.memory}
    for addr in (0x40828a50, 0x40828ab8, 0x40828b20):
        assert addr in mem_addrs or any(
            m.addr <= addr < m.addr + m.size for m in spec.memory
        ), f"expected BSS scratch 0x{addr:x} in MemRanges, got {sorted(mem_addrs)}"
        assert not any(
            g.kind == "non_firmware" and f"addr=0x{addr:x}" in g.context
            for g in spec.coverage_gaps
        )

    # Incidental IROM/rodata sources must not appear once DRAM writes exist.
    for m in spec.memory:
        assert not (0x42000000 <= m.addr < 0x43000000 and "source" in m.reason), (
            f"unexpected rodata source in spec: {m}"
        )

    # Play path hits FreeRTOS list helpers and/or heap stubs → gaps.
    assert spec.coverage_gaps, "expected CoverageGaps from permanent stubs or non-firmware touches"
    gap_kinds = {g.kind for g in spec.coverage_gaps}
    assert gap_kinds & {"rtos", "heap", "lock", "hw", "stack_scratch", "non_firmware"}

    # JSON round-trip of a real run
    again = json.loads(spec.to_json())
    assert again["entry_va"] == hex(FILELOAD_DISPATCH)
    assert isinstance(again["memory"], list)
    assert isinstance(again["coverage_gaps"], list)
