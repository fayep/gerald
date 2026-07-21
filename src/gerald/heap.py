"""Real, registry-backed fake heap allocator for tracing firmware.bin.

Every trace tool in this directory that reaches a real ESP-IDF heap
allocator (F30 @ 0x408149e4, F34 @ 0x408005b0, ...) has needed the exact
same fix: stub it with a bump allocator, because the real one walks into
uninitialized heap-region descriptor tables and hangs or returns NULL
(see STDLIB_OFFSETS.md's several writeups of this). Until now that stub
was copy-pasted ad hoc into strace_addr.py, trace_fileload_dispatch.py,
and one-off scripts, each with its own private scratch-memory bookkeeping
and no record of what got allocated where.

This module is the one real implementation. Beyond just handing back a
pointer, every allocation gets registered in struct_registry.py, keyed by
CALLSITE (the return address at the moment of the call -- the stable key
per struct_registry's own design, since the returned pointer itself is
never stable across runs/allocation order) via `registry.record_alloc()`,
which creates/reuses an `H{n}m` tag for that callsite and records every
distinct size actually requested from it under that entry's `_size` list.

Usage:
    from gerald.heap import HeapAllocator
    heap = HeapAllocator(emu)
    heap.install(0x408149e4)   # F30
    heap.install(0x408005b0)   # F34 -- also single-arg-size in the common
                               # case exercised so far (a0=size); if a
                               # future trace needs its real a1/a2/a3
                               # MALLOC_CAP flags respected rather than
                               # ignored, extend install() rather than
                               # copy-pasting another ad hoc stub.
    ... run the trace ...
    heap.dump()                # what got allocated, from where, how big
"""
from __future__ import annotations

import capstone
from esptool.bin_image import LoadFirmwareImage

from unicorn.riscv_const import UC_RISCV_REG_A0, UC_RISCV_REG_RA, UC_RISCV_REG_PC, UC_RISCV_REG_SP

from gerald.cave import CaveEmulator
from gerald.registry import registry as default_registry

_MD = capstone.Cs(capstone.CS_ARCH_RISCV, capstone.CS_MODE_RISCV32 | capstone.CS_MODE_RISCVC)


def _load_segments(firmware: str = "firmware.bin"):
    img = LoadFirmwareImage("esp32c5", firmware)
    return [(seg.addr, seg.addr + len(seg.data), bytes(seg.data)) for seg in img.segments]


def _read_static(segs, va: int, n: int):
    for start, end, data in segs:
        if start <= va < end:
            return data[va - start: va - start + n]
    return None


def find_ra_save_offset(segs, callsite_va: int, back_window: int = 0x400, fwd_window: int = 0x20):
    """Given an address INSIDE some function (typically a return address --
    the point right after that function made a call), find where that
    function's OWN prologue stashed ITS incoming `ra`. Needed because a
    non-leaf RISC-V function must save its incoming `ra` to the stack
    before making any further call (a nested `jal`/`jalr` clobbers the
    register) -- so this offset, read off the CURRENT stack pointer while
    paused inside that function, gives you the function's own caller: the
    "frame above" the immediate callsite, without needing a symbol table
    or a full function-boundary database.

    Works by disassembling a window ending at callsite_va (RVC
    instructions are 2-byte aligned and self-describing, so a capstone
    disasm starting anywhere on a 2-byte boundary resyncs correctly),
    finding the LAST stack-frame-opening instruction at or before
    callsite_va (a real prologue, not a false positive earlier in the
    window -- taking the last one is what makes this robust to scanning
    across an unrelated preceding function), then scanning forward a
    short distance for the first `sw ra,OFF(sp)`/`c.swsp ra,OFF(sp)`.
    Returns None if no such pattern is found (e.g. a leaf-shaped prologue
    was misidentified, or ra is saved via an unusual pattern this doesn't
    recognize) -- callers should treat that as "can't resolve, fall back
    to the immediate callsite" rather than guessing."""
    data = _read_static(segs, callsite_va - back_window, back_window + 4)
    if data is None:
        return None
    insns = list(_MD.disasm(data, callsite_va - back_window))

    prologue_addr = None
    for insn in insns:
        if insn.address > callsite_va:
            break
        ops = insn.op_str.replace(" ", "")
        imm = None
        try:
            if insn.mnemonic == "addi" and ops.startswith("sp,sp,-"):
                imm = int(ops.split(",")[-1], 0)
            elif insn.mnemonic == "c.addi" and ops.startswith("sp,-"):
                imm = int(ops.split(",")[-1], 0)
            elif insn.mnemonic == "c.addi16sp" and ops.startswith("sp,-"):
                imm = int(ops.split(",")[-1], 0)
        except ValueError:
            imm = None
        if imm is not None and imm < 0:
            prologue_addr = insn.address
    if prologue_addr is None:
        return None

    for insn in insns:
        if insn.address < prologue_addr or insn.address > prologue_addr + fwd_window:
            continue
        if insn.mnemonic in ("sw", "c.swsp") and insn.op_str.split(",")[0].strip() == "ra":
            off_part = insn.op_str.split(",")[-1].strip()
            try:
                return int(off_part.split("(")[0], 0)
            except ValueError:
                return None
    return None


class HeapAllocator:
    def __init__(self, emu: CaveEmulator, base: int = 0x91000000, size: int = 0x400000,
                 registry=default_registry, echo: bool = True, firmware: str = "firmware.bin",
                 collector=None):
        self.emu = emu
        self.registry = registry
        self.echo = echo
        self.collector = collector
        self.base = base
        self.next = base
        self.end = base + size
        emu.uc.mem_map(base, size)
        self.allocations: list[dict] = []  # for this run only, not persisted
        self._segs = _load_segments(firmware)
        self._ra_offset_cache: dict[int, int | None] = {}
        self._hits_this_run: dict[str, int] = {}  # name -> call count, THIS run only

    def _bump(self, size: int) -> int:
        ptr = self.next
        aligned = (size + 0xF) & ~0xF  # 16-byte align, matches real allocator behavior closely enough
        self.next += aligned
        if self.next > self.end:
            raise MemoryError(
                f"HeapAllocator scratch arena exhausted (base={hex(self.base)}, "
                f"size={hex(self.end - self.base)}) -- construct with a bigger `size`")
        return ptr

    def _frame_above(self, callsite: int, sp: int) -> int | None:
        """Resolve the caller of whatever function callsite sits inside --
        see find_ra_save_offset() for the technique and why this matters
        (a callsite can be inside a reusable helper like a calloc-shaped
        wrapper, in which case attributing allocations to callsite alone
        collapses every real, distinct caller of that helper into one
        registry entry)."""
        if callsite not in self._ra_offset_cache:
            self._ra_offset_cache[callsite] = find_ra_save_offset(self._segs, callsite)
        offset = self._ra_offset_cache[callsite]
        if offset is None:
            return None
        try:
            raw = bytes(self.emu.uc.mem_read(sp + offset, 4))
        except Exception:
            return None
        return int.from_bytes(raw, "little")

    def install(self, malloc_va: int):
        """Stub a single-arg (a0=size) -> pointer-in-a0 allocator at
        malloc_va. Every call gets bump-allocated real space AND
        registered in struct_registry, keyed by the FRAME-ABOVE call site
        when resolvable (the real caller of whatever function invoked
        this allocator -- see _frame_above()/find_ra_save_offset()),
        falling back to the immediate callsite (ra at the moment of the
        call) if that resolution fails. Falling back matters: it means
        every call site the allocator is reached through still gets
        recorded even when the frame-above technique can't identify a
        prologue (e.g. an unusual or optimized-away one), rather than
        silently dropping the allocation from the registry."""
        uc = self.emu.uc

        def handler(e):
            size = uc.reg_read(UC_RISCV_REG_A0)
            immediate_callsite = uc.reg_read(UC_RISCV_REG_RA)
            sp = uc.reg_read(UC_RISCV_REG_SP)
            above = self._frame_above(immediate_callsite, sp)
            callsite = above if above is not None else immediate_callsite
            ptr = self._bump(size)
            note = f"allocator entry point {hex(malloc_va)}"
            if above is not None:
                note += f", reached via helper call at {hex(immediate_callsite)}"
            name = self.registry.record_alloc(callsite, size, note=note)
            self.allocations.append({
                "callsite": callsite, "immediate_callsite": immediate_callsite,
                "size": size, "ptr": ptr, "name": name,
            })

            # A call site hit more than once IN A SINGLE RUN is a real,
            # different signal than "seen the same size across separate
            # historical runs" (what classify_alloc_site's type-factory
            # read is based on). It's consistent with a loop/array
            # initializer -- N independent objects sharing one call
            # site, each presumably persisted into its own slot
            # somewhere else -- not one singleton object reused. Flag it
            # once (not on every subsequent hit) so the tag doesn't get
            # silently misread as scoped to a single object when it may
            # actually denote "one element of a per-iteration factory."
            # This is a hint to go verify, not a proof -- we don't trace
            # where the returned pointer gets stored, so it can't
            # confirm each instance actually lands in a distinct slot.
            self._hits_this_run[name] = self._hits_this_run.get(name, 0) + 1
            if self._hits_this_run[name] == 2:
                self.registry.describe(name,
                    "NOTE: this call site was hit more than once within a single "
                    "trace run -- consistent with a loop/array-initializer allocating "
                    "several independent objects, not one singleton reused. Treat "
                    "this tag as possibly scoped to one per-iteration instance rather "
                    "than a single persistent object until verified where each "
                    "returned pointer actually gets stored.")
            if self.collector is not None:
                self.collector.note_gap(
                    "heap",
                    "allocator stubbed; device pointer/contents unknown",
                    context=f"callsite=0x{callsite:x} size=0x{size:x}",
                )
            if self.echo:
                via = f" (via helper call at {hex(immediate_callsite)})" if above is not None else ""
                print(f"[heap_alloc] {name}: {hex(size)} bytes for callsite {hex(callsite)}{via} -> ptr {hex(ptr)}")
            uc.reg_write(UC_RISCV_REG_A0, ptr)
            uc.reg_write(UC_RISCV_REG_PC, immediate_callsite)
        self.emu.stub(malloc_va, handler)

    def dump(self):
        print(f"--- {len(self.allocations)} allocation(s) this run ---")
        for a in self.allocations:
            print(f"  {a['name']}: {hex(a['size'])} bytes at callsite {hex(a['callsite'])} -> {hex(a['ptr'])}")
