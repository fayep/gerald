"""Loop back-edge detection for Unicorn traces of firmware.bin.

We care about FLOW right now -- which distinct code paths a trace
reaches -- not how many times a real loop iterates. Letting a genuine
loop spin to an instruction cap (as `fileload_task`'s dispatch just did,
5,000,000 instructions cycling through only 1,728 unique addresses to
find a single FreeRTOS list-insertion loop) wastes the whole trace
budget re-executing code already disassembled, without discovering
anything new.

The fix: stop the instant a BRANCH or plain JUMP is about to land on an
address already executed *within the current call frame*. This is the
control-flow-graph definition of a loop back-edge. The "within the
current call frame" qualifier is not optional -- an earlier version of
this tool tracked "already executed" globally across the whole trace,
which is a real bug, not a simplification: a shared helper (e.g. the
calloc-shaped wrapper found tracing F31l/heap_alloc.py) reached from
several different real call sites would have its own internal branches
falsely flagged as loop back-edges the second time it's called, purely
because an EARLIER, unrelated invocation had already visited the same
internal address. That's legitimate reuse via a genuine CALL, not a
repeat -- and must not trigger this. Only a branch/jump that does NOT
save a live return address (no `jal`/`jalr`/`c.jal` saving to `ra`)
landing on code already visited SINCE THE MOST RECENT CALL BOUNDARY
counts, because that's the only kind of edge whose entire purpose is
"go back and do this again" rather than "go somewhere else and come
back." Implemented as a stack of `seen` sets, one per live call frame
(pushed on a call, popped on that call's matching return), so a loop
inside a function that itself calls something is unaffected by what the
callee visited, and a helper called from N different real sites gets N
independent fresh scopes rather than one contaminated global one.

Capstone's op_str for `jal`/`jalr` on this build doesn't surface the
destination register (STDLIB_OFFSETS.md already notes it hides rd for
the common "call" pseudo-instruction form), and RISC-V regs_access()
isn't implemented for control-flow instructions in this Capstone
version either (confirmed empirically: raises CS_ERR_ARCH for jal/c.j,
works fine for ordinary data instructions) -- so this decodes rd
directly from the raw instruction bits rather than trusting either.
`c.j` vs `c.jal` needs no such decoding -- RVC dedicates distinct
mnemonics to "compressed jump, no return" vs "compressed jump-and-link,
always rd=ra", so the mnemonic alone settles it for those.
"""
from __future__ import annotations

import capstone

from unicorn import UC_HOOK_CODE

from gerald.cave import CaveEmulator
from gerald.registry import registry as default_registry

_MD = capstone.Cs(capstone.CS_ARCH_RISCV, capstone.CS_MODE_RISCV32 | capstone.CS_MODE_RISCVC)

_BRANCH_MNEMONICS = {
    "beq", "bne", "blt", "bge", "bltu", "bgeu",
    # capstone renames beq/bne/blt/bge to these pseudo-mnemonics whenever
    # one operand is the zero register -- confirmed empirically (not
    # guessed), all six forms across both the 32-bit and compressed
    # encodings actually occur:
    "beqz", "bnez", "bltz", "bgtz", "bgez", "blez",
    "c.beqz", "c.bnez",
}


def _rd_field(word4: bytes) -> int:
    """rd field (bits [11:7]) of a 32-bit RV32I instruction -- same bit
    position for both jal (UJ-type) and jalr (I-type)."""
    word = int.from_bytes(word4, "little")
    return (word >> 7) & 0x1F


class Edge:
    """Classification of one instruction's control-flow shape.
    `is_conditional` only means something when `is_loop_closing` is True
    -- it distinguishes a real BRANCH (has a genuine fallthrough
    alternative if not taken) from a plain unconditional JUMP (`c.j`, or
    `jal`/`jalr` with rd=x0 -- no return address saved, no alternative
    either: there is no real "fallthrough" for an unconditional jump,
    forcing one fabricates a control-flow edge that doesn't exist in the
    real program)."""
    __slots__ = ("is_loop_closing", "is_conditional", "is_call", "target", "size")

    def __init__(self, is_loop_closing=False, is_conditional=False, is_call=False, target=None, size=0):
        self.is_loop_closing = is_loop_closing
        self.is_conditional = is_conditional
        self.is_call = is_call
        self.target = target
        self.size = size


def classify(uc, address: int) -> Edge:
    """Decode the instruction at address and classify it. `is_loop_closing`
    is True only for a branch or a jump/call that does NOT save a live
    return address (rd==x0) -- the edges that mean "go back and repeat",
    never a genuine call. `is_call` is True for anything that DOES save a
    return address (rd==ra, the only case this codebase's compiler
    output uses -- see STDLIB_OFFSETS.md's calling-convention notes)."""
    try:
        data = bytes(uc.mem_read(address, 4))
    except Exception:
        return Edge()
    insns = list(_MD.disasm(data, address))
    if not insns:
        return Edge()
    insn = insns[0]
    mnem = insn.mnemonic
    size = insn.size

    if mnem in _BRANCH_MNEMONICS:
        imm_str = insn.op_str.split(",")[-1].strip()
        try:
            return Edge(is_loop_closing=True, is_conditional=True, target=insn.address + int(imm_str, 0), size=size)
        except ValueError:
            return Edge(size=size)

    # Capstone may print the jal-x0 / RVC jump pseudo as `j` or `c.j`.
    if mnem in ("c.j", "j"):
        try:
            return Edge(is_loop_closing=True, is_conditional=False, target=insn.address + int(insn.op_str.strip(), 0), size=size)
        except ValueError:
            return Edge(size=size)

    if mnem == "c.jal":
        return Edge(is_call=True, size=size)  # RVC call, always rd=ra

    if mnem == "jal":
        rd = _rd_field(data[:4])
        try:
            target = insn.address + int(insn.op_str.strip(), 0)
        except ValueError:
            return Edge(size=size)
        if rd == 0:
            return Edge(is_loop_closing=True, is_conditional=False, target=target, size=size)  # plain jump, no call
        return Edge(is_call=True, size=size)  # rd==ra (or another live reg) -- a real call

    if mnem == "jalr":
        rd = _rd_field(data[:4])
        # jalr's target depends on a register value, not a static
        # immediate, so it's never resolvable as is_loop_closing here
        # (we'd need the live register value, which the hook has but
        # this static classify() doesn't) -- rd==0 (the `ret`/`jr`
        # shape) already ends a function rather than looping, so this
        # just needs to not be misclassified as a call.
        return Edge(is_call=(rd != 0), size=size)

    if mnem == "c.jalr":
        return Edge(is_call=True, size=size)  # compressed jalr rd=ra,rs1,0 -- always a call

    if mnem in ("c.jr", "jr"):
        return Edge(size=size)  # return -- not loop-closing, not a call

    return Edge(size=size)


class LoopDetected(Exception):
    def __init__(self, edge_address: int, target: int, insns_executed: int):
        self.edge_address = edge_address
        self.target = target
        self.insns_executed = insns_executed
        super().__init__(
            f"loop back-edge at {hex(edge_address)} -> {hex(target)} "
            f"after {insns_executed} instructions")


def install(emu: CaveEmulator, registry=default_registry, label_note: str = ""):
    """Install the loop guard on emu. Raises LoopDetected the moment a
    branch/jump (not a call) targets an address already visited within
    the CURRENT call frame (see module docstring for why frame-scoping
    matters, not just global "already seen"). The target gets registered
    as an `L{n}` label in struct_registry -- exactly the "loop back-edge
    target" case name_label() exists for -- so it's a stable, reusable
    tag next time the same loop is found, not a bare address to
    re-derive."""
    uc = emu.uc
    seen_stack: list[set[int]] = [set()]  # one frame per live call; [0] is the outermost
    pending_returns: list[int] = []       # matching return address per pushed frame

    def hook(uc_, address, size, data):
        # pop any frames we've returned past (a call's return address
        # was reached -- possibly skipping stub-redirected frames, so
        # pop everything whose return address we've now reached or
        # passed, not just a single frame, in case of tail calls)
        while pending_returns and address == pending_returns[-1]:
            pending_returns.pop()
            seen_stack.pop()

        current = seen_stack[-1]
        current.add(address)

        edge = classify(uc, address)
        if edge.is_loop_closing and edge.target is not None and edge.target in current:
            name = registry.name_label(
                edge.target,
                note=f"loop back-edge target (edge at {hex(address)}). {label_note}".strip())
            raise LoopDetected(address, edge.target, sum(len(s) for s in seen_stack))
        if edge.is_call:
            pending_returns.append(address + edge.size)
            seen_stack.append(set())
    uc.hook_add(UC_HOOK_CODE, hook)
