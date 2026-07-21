"""Generic 'strace'-style Unicorn trace for firmware.bin: point it
at any function entry address and it logs every known ROM libc call and
every known documented firmware call (fopen/fclose/opendir/readdir/...)
that function makes along the way, with real typed arguments decoded from
each function's actual signature -- the same signature-driven logging
built for install_rom_libc_stubs() in stdlib_calls.py, just generalized to
run starting from an arbitrary address instead of one hardcoded entry
point.

This does NOT try to fully emulate the target to completion. It stops at
whichever of these happens first, same as trace_fileload_dispatch.py:
  - a clean return (RA hits the sentinel)
  - the recognized idle terminus (0x4080e48a -- see STDLIB_OFFSETS.md)
  - an unrecoverable Unicorn error
  - the instruction cap

Anything NOT in the known-signature tables gets the same blind
"auto-stub with an instant no-op return" treatment as before -- fine for
seeing control-flow shape, not to be trusted for correctness of anything
downstream of an unknown call.

Usage:
    gerald strace 0x4213ce6a
    gerald strace 0x42025eaa --checkpoint examples/fileload_play_checkpoint.json \\
        --stub-return0 0x4201c7b8

Bare `--a0 0x3f800000` is NOT enough for fileload_dispatch: the unmapped
hook maps zeros there, so task-type at +0x494 stays 0 and you thrash in
alloc/idle paths until the insn cap. Use a checkpoint that fills the
struct (play=4 at +0x494), and usually stub fileload_validate to return 0.
"""
from __future__ import annotations

import argparse

from unicorn import (
    UC_HOOK_CODE, UC_HOOK_MEM_UNMAPPED, UC_HOOK_INTR,
    UC_MEM_FETCH_UNMAPPED, UcError,
)
from unicorn.riscv_const import (
    UC_RISCV_REG_A0, UC_RISCV_REG_RA, UC_RISCV_REG_PC, UC_RISCV_REG_GP,
)

from gerald.cave import CaveEmulator, PAGE
from gerald.stdlib import (
    install_rom_libc_stubs, _format_typed_arg, _ARG_REGS_A0_A7,
)
from gerald.heap import HeapAllocator
from gerald.targets.default import (
    GP_VALUE,
    IDLE_TERMINUS_VA,
    SENTINEL,
    MALLOC_VAS,
    KNOWN_FUNC_SIGNATURES,
)


class _ReachedIdle(Exception):
    pass


class _ReachedSentinel(Exception):
    pass


def install_known_func_observer(emu: CaveEmulator):
    """Log calls into KNOWN_FUNC_SIGNATURES addresses without touching
    control flow (no emu.stub() -- that would redirect PC via ret(), which
    is wrong here since these are real mapped functions we want to keep
    actually executing, not fake)."""
    by_va = {sig["va"]: (name, sig) for name, sig in KNOWN_FUNC_SIGNATURES.items()}

    def hook(uc, address, size, data):
        hit = by_va.get(address)
        if hit is None:
            return
        name, sig = hit
        raws = [emu.uc.reg_read(r) for r in _ARG_REGS_A0_A7[:len(sig["args"])]]
        args_str = ", ".join(_format_typed_arg(emu, t, v) for t, v in zip(sig["args"], raws))
        print(f"{name}({args_str})")
    emu.uc.hook_add(UC_HOOK_CODE, hook)


def strace(entry_va: int, args=(0, 0, 0, 0, 0, 0, 0, 0), gp: int = GP_VALUE,
           max_insns: int = 300_000, firmware: str = "firmware.bin",
           checkpoint: dict | str | None = None,
           stub_return0: list[int] | None = None,
           collector=None,
           echo: bool = True):
    from gerald.checkpoint import (
        apply_checkpoint, format_provenance, install_checkpoint_stubs,
        load_checkpoint,
    )
    from gerald.capture_spec import (
        install_permanent_void_stubs, seed_regs_from_checkpoint_and_registry,
    )

    emu = CaveEmulator(firmware)
    uc = emu.uc

    ckpt = None
    if checkpoint is not None:
        ckpt = load_checkpoint(checkpoint) if isinstance(checkpoint, str) else checkpoint
        if "gp" in ckpt:
            gp = ckpt["gp"]
        if args == (0, 0, 0, 0, 0, 0, 0, 0) and ckpt.get("regs"):
            args = tuple(ckpt["regs"].get(f"a{i}", 0) for i in range(8))

    if collector is not None:
        collector.set_segments_from_emu(emu)
        seed_regs_from_checkpoint_and_registry(collector, ckpt, entry_va)

    install_rom_libc_stubs(emu, echo=echo, collector=collector)
    if echo:
        install_known_func_observer(emu)             # log only, real body still runs

    heap = HeapAllocator(emu, echo=echo, collector=collector)
    for va in MALLOC_VAS:
        heap.install(va)

    # Checkpoint stubs first, then CLI --stub-return0 (CLI can add more).
    if ckpt is not None:
        install_checkpoint_stubs(emu, ckpt, echo=echo)
    for va in stub_return0 or []:
        def _ret0(e, _ret=0):
            e.uc.reg_write(UC_RISCV_REG_A0, _ret)
            e.uc.reg_write(UC_RISCV_REG_PC, e.uc.reg_read(UC_RISCV_REG_RA))
        emu.stub(va, _ret0)
        if echo:
            print(f"[stub] 0x{va:x} -> return 0 (cli)")

    # Permanent void stubs last so their handlers (with CoverageGap side
    # effects) win over any overlapping checkpoint void stubs.
    install_permanent_void_stubs(emu, collector=collector, echo=echo)

    for reg, val in zip(_ARG_REGS_A0_A7, args):
        uc.reg_write(reg, val)
    uc.reg_write(UC_RISCV_REG_GP, gp)
    if ckpt is not None:
        apply_checkpoint(emu, ckpt)
        # Re-apply explicit CLI args that differ from defaults so
        # `--a0 … --checkpoint …` can override the JSON.
        for reg, val in zip(_ARG_REGS_A0_A7, args):
            if val != 0:
                uc.reg_write(reg, val)

    def unmapped_hook(uc_, access, address, size, value, data):
        page = address & ~(PAGE - 1)
        try:
            uc.mem_map(page, PAGE)
        except UcError:
            pass
        if access == UC_MEM_FETCH_UNMAPPED:
            uc.mem_write(page, b"\x82\x80" * (PAGE // 2))  # c.jr ra
            if echo:
                print(f"  [auto-stub] unknown call target {hex(address)} -- instant no-op return")
        else:
            uc.mem_write(page, b"\x00" * PAGE)
        return True
    uc.hook_add(UC_HOOK_MEM_UNMAPPED, unmapped_hook)

    def intr_hook(uc_, intno, data):
        pass  # absorb CLIC CSR (mintthresh) traps -- see STDLIB_OFFSETS.md
    uc.hook_add(UC_HOOK_INTR, intr_hook)

    def idle_hook(uc_, address, size, data):
        if address == IDLE_TERMINUS_VA:
            raise _ReachedIdle()
    uc.hook_add(UC_HOOK_CODE, idle_hook)

    trace = []
    uc.hook_add(UC_HOOK_CODE, lambda uc_, address, size, data: trace.append(address))

    uc.reg_write(UC_RISCV_REG_RA, SENTINEL)
    emu.stub(SENTINEL, lambda e: (_ for _ in ()).throw(_ReachedSentinel()))

    if echo:
        print(f"--- strace of 0x{entry_va:x} ---")
        if ckpt is not None:
            a0 = uc.reg_read(_ARG_REGS_A0_A7[0])
            print(f"(checkpoint active; a0=0x{a0:x})")
            print(f"({format_provenance(ckpt)})")
    try:
        uc.emu_start(entry_va, 0, count=max_insns)
        if echo:
            print(f"--- stopped: instruction cap ({max_insns}) reached after {len(trace)} instructions ---")
    except _ReachedSentinel:
        if echo:
            print(f"--- returned cleanly after {len(trace)} instructions ---")
    except _ReachedIdle:
        if echo:
            print(f"--- reached known idle terminus (0x{IDLE_TERMINUS_VA:x}) "
                  f"after {len(trace)} instructions -- nothing further to learn "
                  f"without a real scheduler/timer model ---")
    except UcError as e:
        if echo:
            pc = uc.reg_read(UC_RISCV_REG_PC)
            print(f"--- UNICORN ERROR at pc={hex(pc)}: {e} ---")
            print("last 15 instructions:", [hex(a) for a in trace[-15:]])

    return collector


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("address", help="function entry VA, e.g. 0x4213ce6a")
    for i in range(8):
        p.add_argument(f"--a{i}", default="0", help=f"initial a{i} register value (default 0)")
    p.add_argument("--gp", default=hex(GP_VALUE))
    p.add_argument("--max-insns", type=int, default=300_000)
    p.add_argument("--firmware", default="firmware.bin")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--stub-return0", action="append", default=[],
                   help="VA to stub as instant return 0 (repeatable)")
    ns = p.parse_args()

    entry = int(ns.address, 0)
    reg_args = tuple(int(getattr(ns, f"a{i}"), 0) for i in range(8))
    stubs = [int(v, 0) for v in ns.stub_return0]
    strace(entry, args=reg_args, gp=int(ns.gp, 0), max_insns=ns.max_insns,
           firmware=ns.firmware, checkpoint=ns.checkpoint, stub_return0=stubs)
