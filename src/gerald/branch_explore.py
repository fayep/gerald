"""Bounded, deterministic branch explorer for firmware.bin.

The problem this solves: every trace tool in this directory (`strace_addr.py`,
`trace_fileload_dispatch.py`) follows exactly ONE path through the code --
whichever branch the fake register/memory state we set up happens to take.
That's fine for "what does this specific call do," but it silently hides
every OTHER branch of a dispatch/conditional chain -- you'd need a separate,
hand-crafted fake struct per branch to see each one, and it's easy to never
notice a branch even exists.

The fix, and the reason this is safe to do here: a full run to a recognized
terminus (clean return / idle terminus / error / instruction cap -- see
strace_addr.py) is only ~2000 instructions and finishes in well under a
tenth of a second. That means we don't need real CPU/memory snapshot-restore
machinery -- we can just re-run the WHOLE thing from the real entry point,
as many times as we want, and force exactly one branch decision to go the
other way each time.

Mechanism for forcing a branch: identical to how emu.stub() already works
throughout this project. Unicorn's UC_HOOK_CODE callback fires BEFORE the
instruction at that address retires; if the callback rewrites PC, Unicorn
fetches from the NEW pc instead of ever executing the real instruction. So
to force a conditional branch the "other way," we don't need to touch any
register the comparison depends on -- just compute both possible next-PCs
(taken = addr+imm, fallthrough = addr+size) once via a quick single-
instruction disasm, and when this is the one decision point we're
overriding this run, write PC directly to whichever target we want.

Scope/caveats:
- Targets a specific branch ADDRESS, not "the Nth time we reach this
  address." Fine for the common case (a dispatch chain that only executes
  once per run before reaching a terminus); a branch inside a real loop
  would need "flip only the Kth occurrence" to explore meaningfully, not
  implemented here.
- This is a "1-hop neighborhood" explorer: it runs the natural (unforced)
  baseline path once, then re-runs once per branch ENCOUNTERED ON THAT
  BASELINE PATH, each time forcing just that one branch the other way (all
  earlier branches replay naturally/unforced). It does not recursively
  explore the branches newly encountered on a flipped path -- that's a
  reasonable next step if you need full combinatorial coverage, not built
  here to keep this simple and always terminate in O(branches on the
  baseline path) runs.
"""
from __future__ import annotations

from unicorn import UC_HOOK_CODE, UC_HOOK_MEM_UNMAPPED, UC_HOOK_INTR, UC_MEM_FETCH_UNMAPPED, UcError
from unicorn.riscv_const import UC_RISCV_REG_RA, UC_RISCV_REG_PC, UC_RISCV_REG_GP

from gerald.cave import CaveEmulator, PAGE
from gerald.strace import GP_VALUE, IDLE_TERMINUS_VA, SENTINEL, install_rom_libc_stubs, install_known_func_observer

import capstone

_MD = capstone.Cs(capstone.CS_ARCH_RISCV, capstone.CS_MODE_RISCV32 | capstone.CS_MODE_RISCVC)

BRANCH_MNEMONICS = {
    "beq", "bne", "blt", "bge", "bltu", "bgeu",
    # capstone renames beq/bne/blt/bge to these pseudo-mnemonics whenever
    # one operand is the zero register -- confirmed empirically (see
    # loop_guard.py, found and fixed there first): "bnez"/"beqz" were
    # missing here too, a real gap, not just a possible one.
    "beqz", "bnez", "bltz", "bgtz", "bgez", "blez",
    "c.beqz", "c.bnez",
}


def _decode_branch(uc, address):
    """If the instruction at address is a conditional branch, return
    (size, taken_target, fallthrough_target); else None. Reads live
    emulator memory (not the static image) so this works even for
    self-modifying/patched bytes, though none of this project's targets
    need that."""
    try:
        data = bytes(uc.mem_read(address, 4))
    except UcError:
        return None
    insns = list(_MD.disasm(data, address))
    if not insns:
        return None
    insn = insns[0]
    if insn.mnemonic not in BRANCH_MNEMONICS:
        return None
    imm_str = insn.op_str.split(",")[-1].strip()
    try:
        imm = int(imm_str, 0)
    except ValueError:
        return None
    taken = insn.address + imm
    fallthrough = insn.address + insn.size
    return insn.size, taken, fallthrough


class _Done(Exception):
    def __init__(self, terminus):
        self.terminus = terminus


def run_path(entry_va, setup_fn, forced: dict[int, int] | None = None,
             max_insns: int = 50_000, firmware: str = "firmware.bin"):
    """Run one path from entry_va. `setup_fn(emu)` does target-specific
    memory/register setup (the fake struct, VALIDATE_FN stub, etc.) --
    same shape as trace_fileload_dispatch.py's own setup, just factored out
    so this tool doesn't need to know about any one target's memory
    layout. Returns (branches, terminus) where branches is an ordered
    list of (addr, taken_target, fallthrough_target, went_to) for every
    conditional branch actually executed on this path."""
    forced = forced or {}
    emu = CaveEmulator(firmware)
    uc = emu.uc

    setup_fn(emu)
    install_rom_libc_stubs(emu, echo=False)
    install_known_func_observer(emu)

    def unmapped_hook(uc_, access, address, size, value, data):
        page = address & ~(PAGE - 1)
        try:
            uc.mem_map(page, PAGE)
        except UcError:
            pass
        if access == UC_MEM_FETCH_UNMAPPED:
            uc.mem_write(page, b"\x82\x80" * (PAGE // 2))
        else:
            uc.mem_write(page, b"\x00" * PAGE)
        return True
    uc.hook_add(UC_HOOK_MEM_UNMAPPED, unmapped_hook)
    uc.hook_add(UC_HOOK_INTR, lambda uc_, intno, data: None)

    branches = []

    def branch_hook(uc_, address, size, data):
        if address == IDLE_TERMINUS_VA:
            raise _Done("idle_terminus")
        info = _decode_branch(uc, address)
        if info is None:
            return
        _, taken, fallthrough = info
        if address in forced:
            went_to = forced[address]
            uc.reg_write(UC_RISCV_REG_PC, went_to)  # skip the real branch entirely
        else:
            went_to = None  # filled in after the fact, once we see where PC actually goes
        branches.append([address, taken, fallthrough, went_to])
    uc.hook_add(UC_HOOK_CODE, branch_hook)

    # fill in the natural (non-forced) branch outcomes by watching the
    # very next executed address after each branch we didn't override
    def resolve_hook(uc_, address, size, data):
        if branches and branches[-1][3] is None and address != branches[-1][0]:
            branches[-1][3] = address
    uc.hook_add(UC_HOOK_CODE, resolve_hook)

    uc.reg_write(UC_RISCV_REG_RA, SENTINEL)
    emu.stub(SENTINEL, lambda e: (_ for _ in ()).throw(_Done("returned")))

    try:
        uc.emu_start(entry_va, 0, count=max_insns)
        terminus = f"instruction cap ({max_insns})"
    except _Done as d:
        terminus = d.terminus
    except UcError as e:
        terminus = f"error: {e} @ pc={hex(uc.reg_read(UC_RISCV_REG_PC))}"

    return [tuple(b) for b in branches if b[3] is not None], terminus


def explore(entry_va, setup_fn, scope: tuple[int, int], max_insns=50_000, firmware="firmware.bin"):
    """Run the natural baseline path, then one variant per branch
    encountered on it WITHIN `scope` (lo, hi) -- a deliberate, required
    bound, not an afterthought. A real function's baseline path routinely
    passes through hundreds of branches belonging to totally unrelated
    stdlib/RTOS/logging internals on the way to a terminus (confirmed
    directly: an unscoped first run against fileload_task's dispatch
    produced 183 branch variants, nearly all of them idle-loop and libc
    internals with zero bearing on the actual dispatch logic being
    studied). Exploring every branch the tool happens to pass through
    is exactly the un-pinned-down, garden-path failure mode to avoid --
    scope this to the address range of the function you actually care
    about. Prints a table: branch address, natural direction + its
    overall terminus, and what forcing the OTHER direction leads to."""
    lo, hi = scope
    baseline, baseline_terminus = run_path(entry_va, setup_fn, forced={}, max_insns=max_insns, firmware=firmware)
    in_scope = [b for b in baseline if lo <= b[0] < hi]
    print(f"--- baseline path from 0x{entry_va:x}: {len(baseline)} branch(es) total, "
          f"{len(in_scope)} in scope [0x{lo:x}, 0x{hi:x}), terminus = {baseline_terminus} ---\n")

    for addr, taken, fallthrough, went_to in in_scope:
        natural_is_taken = (went_to == taken)
        other_target = fallthrough if natural_is_taken else taken
        _, other_terminus = run_path(entry_va, setup_fn, forced={addr: other_target},
                                      max_insns=max_insns, firmware=firmware)
        natural_label = "taken" if natural_is_taken else "not-taken"
        other_label = "not-taken" if natural_is_taken else "taken"
        print(f"0x{addr:x}: natural={natural_label} (-> 0x{went_to:x}, "
              f"overall path terminus = {baseline_terminus})")
        print(f"           forced {other_label} (-> 0x{other_target:x}): terminus = {other_terminus}")
