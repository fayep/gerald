"""CaptureSpec: what a concrete strace run touched, filtered for device dump.

Built from one checkpoint-driven path (not roadmap's branch-forcing walk).
Capturable addresses = firmware.bin image segments ∪ target DEVICE_RAM_RANGES
(runtime .bss that has no flash bytes). Emulator stack/heap fiction become
CoverageGaps. See module docs / capture_parse for the dump pipeline.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from unicorn.riscv_const import UC_RISCV_REG_PC, UC_RISCV_REG_RA

# Default budget before Stage 4's tighter LP-SRAM check. Large enough for
# a task struct + a few BSS buffers; small enough to force ranking.
DEFAULT_BYTE_BUDGET = 0x1800  # 6 KiB

# Prefer larger firmware-resident ranges (task structs, MQTT buffers) over
# tiny incidental copies when trimming to budget.
_MIN_KEEP_SIZE = 4


@dataclass
class MemRange:
    addr: int
    size: int
    reason: str
    source: str  # e.g. "memcpy", "memset", "strcpy"

    def to_dict(self) -> dict:
        return {
            "addr": hex(self.addr),
            "size": hex(self.size),
            "reason": self.reason,
            "source": self.source,
        }


@dataclass
class CoverageGap:
    kind: str
    reason: str
    context: str

    def to_dict(self) -> dict:
        return asdict(self)


def _merge_intervals(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ranges:
        return []
    ordered = sorted(ranges)
    out = [ordered[0]]
    for start, stop in ordered[1:]:
        cur_start, cur_stop = out[-1]
        if start <= cur_stop:
            out[-1] = (cur_start, max(cur_stop, stop))
        else:
            out.append((start, stop))
    return out


@dataclass
class CaptureSpec:
    entry_va: int
    regs: list[str] = field(default_factory=list)
    memory: list[MemRange] = field(default_factory=list)
    coverage_gaps: list[CoverageGap] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)
    # Capturable [start, end) pairs: image segments + target DEVICE_RAM_RANGES.
    _segments: list[tuple[int, int]] = field(default_factory=list, repr=False)

    def set_segments_from_emu(self, emu) -> None:
        """Image segments plus on-device .bss that never appears in the flash image."""
        ranges = [
            (seg.addr, seg.addr + len(seg.data)) for seg in emu.img.segments
        ]
        try:
            from gerald.targets.default import DEVICE_RAM_RANGES

            ranges.extend(DEVICE_RAM_RANGES)
        except ImportError:
            pass
        self._segments = _merge_intervals(ranges)

    def addr_in_firmware(self, addr: int, size: int = 1) -> bool:
        """True if [addr, addr+size) is capturable on-device RAM/code/rodata.

        Includes runtime .bss from DEVICE_RAM_RANGES, not only bytes present
        in firmware.bin — .bss is zero-init at boot and absent from the image.
        """
        if size <= 0:
            return False
        end = addr + size
        for start, stop in self._segments:
            if addr >= start and end <= stop:
                return True
        return False

    def note_access(self, addr: int, size: int, *, reason: str, source: str) -> None:
        """Record a memory touch: MemRange if capturable on-device, else gap."""
        if size <= 0:
            return
        if self.addr_in_firmware(addr, size):
            self.memory.append(
                MemRange(addr=addr & 0xFFFFFFFF, size=size, reason=reason, source=source)
            )
            return
        hi = addr & 0xFF000000
        if hi == 0x91000000:
            kind = "heap"
        elif hi == 0x90000000:
            kind = "stack_scratch"
        else:
            # Checkpoint-mapped synthetic RAM, MMIO, etc.
            kind = "non_firmware"
        self.coverage_gaps.append(
            CoverageGap(
                kind=kind,
                reason="not capturable on-device (emulator fiction or unknown region)",
                context=f"addr=0x{addr:x} size=0x{size:x} via {source}",
            )
        )

    def note_gap(self, kind: str, reason: str, context: str) -> None:
        self.coverage_gaps.append(
            CoverageGap(kind=kind, reason=reason, context=context)
        )

    def finalize(self, *, byte_budget: int = DEFAULT_BYTE_BUDGET) -> None:
        """Merge overlapping ranges, rank, trim to budget."""
        self.memory = _merge_ranges(self.memory)
        self.memory = _rank_and_trim(self.memory, byte_budget)
        # Dedup gaps by (kind, context)
        seen: set[tuple[str, str]] = set()
        uniq: list[CoverageGap] = []
        for g in self.coverage_gaps:
            key = (g.kind, g.context)
            if key in seen:
                continue
            seen.add(key)
            uniq.append(g)
        self.coverage_gaps = uniq

    def to_dict(self) -> dict:
        return {
            "entry_va": hex(self.entry_va),
            "regs": list(self.regs),
            "memory": [m.to_dict() for m in self.memory],
            "coverage_gaps": [g.to_dict() for g in self.coverage_gaps],
            "provenance": dict(self.provenance),
            "total_memory_bytes": sum(m.size for m in self.memory),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_strace_run(
        cls,
        entry_va: int,
        *,
        checkpoint: dict | str | None = None,
        firmware: str = "firmware.bin",
        max_insns: int = 300_000,
        stub_return0: list[int] | None = None,
        gp: int | None = None,
        byte_budget: int = DEFAULT_BYTE_BUDGET,
        echo: bool = False,
    ) -> CaptureSpec:
        """Drive one checkpoint-backed strace and return the filled spec."""
        from gerald.strace import strace
        from gerald.targets.default import GP_VALUE

        spec = cls(entry_va=entry_va)
        strace(
            entry_va,
            gp=GP_VALUE if gp is None else gp,
            max_insns=max_insns,
            firmware=firmware,
            checkpoint=checkpoint,
            stub_return0=stub_return0,
            collector=spec,
            echo=echo,
        )
        spec.finalize(byte_budget=byte_budget)
        return spec


def _merge_ranges(ranges: list[MemRange]) -> list[MemRange]:
    if not ranges:
        return []
    ordered = sorted(ranges, key=lambda m: (m.addr, m.size))
    merged: list[MemRange] = []
    for r in ordered:
        if not merged:
            merged.append(r)
            continue
        cur = merged[-1]
        cur_end = cur.addr + cur.size
        r_end = r.addr + r.size
        if r.addr <= cur_end:
            new_end = max(cur_end, r_end)
            sources = sorted({cur.source, r.source})
            merged[-1] = MemRange(
                addr=cur.addr,
                size=new_end - cur.addr,
                reason=cur.reason if cur.size >= r.size else r.reason,
                source="+".join(sources),
            )
        else:
            merged.append(r)
    return merged


def _in_device_ram(addr: int) -> bool:
    """Live DRAM/.bss (incl. runtime BSS beyond the flash image)."""
    try:
        from gerald.targets.default import DEVICE_RAM_RANGES

        for start, stop in DEVICE_RAM_RANGES:
            if start <= addr < stop:
                return True
    except ImportError:
        pass
    # ESP32-C5 internal SRAM bank (covers image-backed DRAM too).
    return 0x40800000 <= addr < 0x40900000


def _is_write(m: MemRange) -> bool:
    """True for dest-side libc touches (what a capture cave should dump)."""
    reason = (m.reason or "").lower()
    if "dest" in reason:
        return True
    if "source" in reason:
        return False
    # Sole-dest ops (no source operand in our stubs).
    return m.source in ("memset", "bzero")


def _is_incidental_image_source(m: MemRange) -> bool:
    """IROM/rodata reads — bytes already in firmware.bin; not live task state.

    Dropped even when the byte budget still has room: spending LP-SRAM on
    flash-resident string templates crowds out the DRAM/.bss buffers the
    capture is for.
    """
    return (not _in_device_ram(m.addr)) and (not _is_write(m))


def _rank_and_trim(ranges: list[MemRange], budget: int) -> list[MemRange]:
    """Prefer DRAM/.bss writes, then DRAM reads; drop incidental rodata sources."""
    candidates = [
        r for r in ranges
        if r.size >= _MIN_KEEP_SIZE and not _is_incidental_image_source(r)
    ]
    ranked = sorted(
        candidates,
        key=lambda m: (
            0 if _in_device_ram(m.addr) else 1,
            0 if _is_write(m) else 1,
            -m.size,
            m.addr,
        ),
    )
    out: list[MemRange] = []
    used = 0
    for r in ranked:
        if used + r.size > budget:
            continue
        out.append(r)
        used += r.size
    return sorted(out, key=lambda m: m.addr)


def seed_regs_from_checkpoint_and_registry(
    spec: CaptureSpec,
    ckpt: dict | None,
    entry_va: int,
) -> None:
    """Union checkpoint `known` with registry func reads for entry_va."""
    regs: list[str] = []
    if ckpt:
        regs.extend(ckpt.get("known") or [])
        if ckpt.get("provenance"):
            spec.provenance = dict(ckpt["provenance"])
    try:
        from gerald.registry import registry

        key = hex(entry_va & 0xFFFFFFFF)
        entry = registry.data.get("func", {}).get(key)
        if entry is None:
            # Also try lookup by display name if registered under another key.
            name = None
            try:
                from gerald.targets.default import known_name_for_va

                name = known_name_for_va(entry_va)
            except Exception:
                pass
            if name:
                found = registry.lookup(name)
                if found:
                    entry = found
        if entry and entry.get("reads"):
            regs.extend(entry["reads"])
    except Exception:
        pass
    # Normalize / dedupe, keep order
    seen: set[str] = set()
    out: list[str] = []
    for r in regs:
        r = str(r).lower().replace("fp", "s0")
        if r not in seen:
            seen.add(r)
            out.append(r)
    spec.regs = out


def install_permanent_void_stubs(
    emu,
    stubs: dict[int, dict] | None = None,
    *,
    collector: CaptureSpec | None = None,
    echo: bool = False,
) -> int:
    """Install void stubs for rtos/lock/hw entries; record gaps when collector set.

    Heap entries are skipped (HeapAllocator owns those VAs).
    """
    if stubs is None:
        from gerald.targets.default import PERMANENT_STUBS

        stubs = PERMANENT_STUBS

    n = 0
    for va, info in stubs.items():
        kind = info.get("kind")
        if kind == "heap":
            continue
        reason = info.get("reason", "permanent stub")

        def _make(v=va, k=kind, r=reason):
            def handler(e):
                if collector is not None:
                    collector.note_gap(
                        k or "unknown",
                        r,
                        context=f"pc=0x{v:x}",
                    )
                e.uc.reg_write(UC_RISCV_REG_PC, e.uc.reg_read(UC_RISCV_REG_RA))
            return handler

        emu.stub(va, _make())
        # HW helper: also stub VA-4 so undecodable fetch can't fault first.
        if kind == "hw":
            emu.stub(va - 4, _make(v=va - 4))
        if echo:
            print(f"[stub] 0x{va:x} -> void ({kind}: {reason})")
        n += 1
    return n
