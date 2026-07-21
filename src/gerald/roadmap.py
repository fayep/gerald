"""Function-at-a-time 'roadmap' builder for firmware.bin: exhausts one
function's own reachable code completely (every internal branch/loop
resolved via the same skip/force-fallthrough rules as before), prints
it as one coherent block, THEN moves to the next function discovered
along the way -- rather than diving into a call the instant it's first
seen and interleaving its disassembly into the middle of the caller's
own listing. Faye's framing: discover a call, label/queue it, keep
processing the CURRENT function until no alternative paths remain, only
then pop the next function off the queue. Produces a much more readable
output -- each function reads as a single block -- and is a more honest
model of "map the codebase" than a single interleaved stream.

This is still `iterate=False`: a first pass whose job is to make the
whole reachable structure fall out cheaply, in one session. A later,
separate `iterate=True` pass -- ordinary strace_addr.py/heap_alloc.py
tracing, which lets real loops and repeat calls actually execute -- is
what answers "how many times" and "what values."

Because calls are now NEVER walked into inline (every call, including
the very first sighting of a brand-new target, gets skipped immediately
and its target queued instead), the "already documented, skip" vs.
"first visit, walk it" distinction that used to apply to calls doesn't
exist anymore -- it's now just "already fully processed, or in the
worklist" (function-level) vs. "not yet seen" (queue it). The label
rule for branches/jumps is unchanged from before: the destination gets
named the moment it's recognized as a real control-flow target, whether
or not it's ever revisited, and a loop back-edge either forces its
conditional branch to fall through (discover forward) or, for an
unconditional jump with no real alternative, ends that path honestly
rather than fabricating one.

Untrusted `jalr`/`c.jalr` sites are treated as knobs: instead of
dropping the edge, we queue every prologue-shaped candidate already
visible in register state (the live base, plus other known GPRs that
hold code pointers formed in this function). That grows the call graph
without inventing mid-body F-entries. Full value-faithful re-walks
(checkpoint stack/RAM, varying post-return a0) remain a later pass.
"""
from __future__ import annotations

import re
from collections import deque
from pathlib import Path

import capstone

from unicorn import UC_HOOK_CODE, UC_HOOK_MEM_UNMAPPED, UC_HOOK_INTR, UC_MEM_FETCH_UNMAPPED, UcError
from unicorn.riscv_const import (
    UC_RISCV_REG_A0, UC_RISCV_REG_A1, UC_RISCV_REG_A2, UC_RISCV_REG_A3,
    UC_RISCV_REG_RA, UC_RISCV_REG_PC, UC_RISCV_REG_GP,
    UC_RISCV_REG_ZERO, UC_RISCV_REG_SP, UC_RISCV_REG_TP, UC_RISCV_REG_T0, UC_RISCV_REG_T1, UC_RISCV_REG_T2,
    UC_RISCV_REG_S0, UC_RISCV_REG_S1,
    UC_RISCV_REG_A4, UC_RISCV_REG_A5, UC_RISCV_REG_A6, UC_RISCV_REG_A7,
    UC_RISCV_REG_S2, UC_RISCV_REG_S3, UC_RISCV_REG_S4, UC_RISCV_REG_S5, UC_RISCV_REG_S6, UC_RISCV_REG_S7,
    UC_RISCV_REG_S8, UC_RISCV_REG_S9, UC_RISCV_REG_S10, UC_RISCV_REG_S11,
    UC_RISCV_REG_T3, UC_RISCV_REG_T4, UC_RISCV_REG_T5, UC_RISCV_REG_T6,
)

from gerald.cave import CaveEmulator, PAGE
from gerald.loop_guard import classify
from gerald.registry import registry as default_registry
from gerald.rom_symbols import rom_symbol_name, is_rom_addr
from gerald.rom_abi import rom_func_io

_MD = capstone.Cs(capstone.CS_ARCH_RISCV, capstone.CS_MODE_RISCV32 | capstone.CS_MODE_RISCVC)

_ARG_REGS = [UC_RISCV_REG_A0, UC_RISCV_REG_A1, UC_RISCV_REG_A2, UC_RISCV_REG_A3]

# Capstone's op_str prints jalr's rs1 as an ABI register NAME (e.g. "ra",
# confirmed empirically: `jalr ra, ra, -0x2ea`), not a bare number -- this
# maps every name Capstone can print to the matching Unicorn register
# constant, so a jalr's runtime target can actually be resolved by
# reading the live register value, rather than left permanently
# unresolvable the way a purely static read would have to.
_REG_NAME_TO_UC = {
    "zero": UC_RISCV_REG_ZERO, "ra": UC_RISCV_REG_RA, "sp": UC_RISCV_REG_SP, "gp": UC_RISCV_REG_GP,
    "tp": UC_RISCV_REG_TP, "t0": UC_RISCV_REG_T0, "t1": UC_RISCV_REG_T1, "t2": UC_RISCV_REG_T2,
    "s0": UC_RISCV_REG_S0, "fp": UC_RISCV_REG_S0, "s1": UC_RISCV_REG_S1,
    "a0": UC_RISCV_REG_A0, "a1": UC_RISCV_REG_A1, "a2": UC_RISCV_REG_A2, "a3": UC_RISCV_REG_A3,
    "a4": UC_RISCV_REG_A4, "a5": UC_RISCV_REG_A5, "a6": UC_RISCV_REG_A6, "a7": UC_RISCV_REG_A7,
    "s2": UC_RISCV_REG_S2, "s3": UC_RISCV_REG_S3, "s4": UC_RISCV_REG_S4, "s5": UC_RISCV_REG_S5,
    "s6": UC_RISCV_REG_S6, "s7": UC_RISCV_REG_S7, "s8": UC_RISCV_REG_S8, "s9": UC_RISCV_REG_S9,
    "s10": UC_RISCV_REG_S10, "s11": UC_RISCV_REG_S11,
    "t3": UC_RISCV_REG_T3, "t4": UC_RISCV_REG_T4, "t5": UC_RISCV_REG_T5, "t6": UC_RISCV_REG_T6,
}

# Writable GPRs snapshotted when deferring a path (sp + working s-regs, etc.).
_DEFER_SNAP_REGS = tuple(dict.fromkeys(
    r for r in _REG_NAME_TO_UC.values() if r != UC_RISCV_REG_ZERO
))


class _FuncDone(Exception):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def resolve_call_target(uc, address: int) -> int | None:
    """Resolve a call instruction's ABSOLUTE target. `jal`/`c.jal` both
    have a real, static PC-relative immediate. `jalr`/`c.jalr` compute
    their target from a LIVE register value at runtime -- resolved here
    by reading the actual register via Unicorn, since we're inside a
    running emulator with real register state available. Per the
    RISC-V spec, `jalr`'s computed target has its LSB cleared."""
    try:
        raw = bytes(uc.mem_read(address, 4))
        insns = list(_MD.disasm(raw, address))
        if not insns:
            return None
        insn = insns[0]
        mnem = insn.mnemonic

        if mnem in ("jal", "c.jal"):
            return insn.address + int(insn.op_str.strip(), 0)

        if mnem == "jalr":
            parts = [p.strip() for p in insn.op_str.split(",")]
            if len(parts) == 3:
                rs1_reg = _REG_NAME_TO_UC.get(parts[1])
                if rs1_reg is not None:
                    base = uc.reg_read(rs1_reg)
                    imm = int(parts[2], 0)
                    return (base + imm) & 0xFFFFFFFE

        if mnem == "c.jalr":
            rs1_reg = _REG_NAME_TO_UC.get(insn.op_str.strip())
            if rs1_reg is not None:
                return uc.reg_read(rs1_reg) & 0xFFFFFFFE
    except Exception:
        pass
    return None


def _alias_for_addr(addr: int, registry=None) -> str | None:
    """Human name for display: ROM > target profile > registry logtag alias."""
    rom = rom_symbol_name(addr)
    if rom:
        return rom
    try:
        from gerald.targets.default import known_name_for_va
        known = known_name_for_va(addr)
        if known:
            return known
    except Exception:
        pass
    if registry is not None:
        return registry.get_func_alias(addr)
    return None


def _esp_log_write_vas() -> set[int]:
    """VAs of esp_log_write (and aliases) from the active target profile."""
    vas: set[int] = set()
    try:
        from gerald.targets.default import KNOWN_FUNCS
        info = KNOWN_FUNCS.get("esp_log_write")
        if info and "va" in info:
            vas.add(int(info["va"]) & 0xFFFFFFFF)
    except Exception:
        pass
    return vas


def _looks_like_log_tag(tag: str) -> bool:
    """ESP-IDF log tags are short identifiers, not format strings / paths."""
    if not (2 <= len(tag) <= 32):
        return False
    if any(c in tag for c in "%\x1b\n\r\t /\\"):
        return False
    return all(c.isalnum() or c in "._-" for c in tag)


# Call-site string annotations: trusted a0..a3 that point at printable C strings.
_CALL_ARG_STR_REGS = ("a0", "a1", "a2", "a3")
_CALL_ARG_STR_MAXLEN = 80
_CALL_ARG_STR_DISPLAY = 48


def _looks_like_annotatable_cstr(raw: bytes) -> bool:
    """True when `raw` is a short printable C string worth dumping on a call."""
    if not raw or len(raw) >= _CALL_ARG_STR_MAXLEN:
        # Empty, or no NUL within maxlen (read_cstr returns a full buffer).
        return False
    return all(0x20 <= b < 0x7F for b in raw)


def _format_cstr_for_comment(s: str) -> str:
    """Quote a C string for a roadmap comment; truncate long values."""
    if len(s) > _CALL_ARG_STR_DISPLAY:
        s = s[: _CALL_ARG_STR_DISPLAY - 3] + "..."
    escaped = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def format_call_arg_strings(emu, known_vals: set[str]) -> str:
    """Annotate trusted call-arg regs that hold printable C-string pointers.

    Returns a bracketed note like ` [a0="/sdcard", a1="r"]`, or "" when
    nothing qualifies. Only a0..a3 are considered — the usual path/fmt/tag
    slots — and only when `known_vals` says this function formed the pointer.
    """
    parts: list[str] = []
    for reg_name in _CALL_ARG_STR_REGS:
        if reg_name not in known_vals:
            continue
        uc_reg = _REG_NAME_TO_UC.get(reg_name)
        if uc_reg is None:
            continue
        ptr = emu.uc.reg_read(uc_reg) & 0xFFFFFFFF
        if ptr == 0:
            continue
        try:
            raw = emu.read_cstr(ptr, maxlen=_CALL_ARG_STR_MAXLEN)
        except Exception:
            continue
        if not raw or not _looks_like_annotatable_cstr(raw):
            continue
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError:
            continue
        parts.append(f"{reg_name}={_format_cstr_for_comment(text)}")
    if not parts:
        return ""
    return " [" + ", ".join(parts) + "]"


def _profile_spawn_code_arg(target_va: int) -> str | None:
    """spawn_code_arg from the active target profile, if this VA is listed."""
    try:
        from gerald.targets.default import KNOWN_FUNCS
        for info in KNOWN_FUNCS.values():
            if (info.get("va") & 0xFFFFFFFF) == (target_va & 0xFFFFFFFF):
                arg = info.get("spawn_code_arg")
                return str(arg) if arg else None
    except Exception:
        pass
    return None


def spawn_code_arg_for(target_va: int, registry) -> str | None:
    """Register holding the task entry for a spawn API, or None."""
    if target_va is None:
        return None
    meta = registry.get_spawn_api(target_va)
    if meta and meta.get("code_arg"):
        return str(meta["code_arg"])
    return _profile_spawn_code_arg(target_va)


def sync_known_spawn_apis(registry) -> int:
    """Persist profile spawn APIs into the registry. Returns how many updated."""
    try:
        from gerald.targets.default import KNOWN_FUNCS
    except Exception:
        return 0
    n = 0
    for name, info in KNOWN_FUNCS.items():
        arg = info.get("spawn_code_arg")
        if not arg or "va" not in info:
            continue
        va = int(info["va"]) & 0xFFFFFFFF
        fname = registry.name_func(va, note=f"known: {name}")
        registry.set_func_alias(fname, name, source="known")
        registry.set_spawn_api(fname, code_arg=str(arg))
        n += 1
    return n


def maybe_discover_spawn_code(
    emu, registry, target_va: int | None, known_vals: set[str],
    code_ranges: list[tuple[int, int]] | None,
) -> list[int]:
    """If this call is a spawn API, return the task-entry VA in code_arg.

    FreeRTOS xTaskCreate(pxTaskCode, ...) is invoked by app code, but the
    OS later calls pxTaskCode — roadmap never sees that edge unless we
    explicitly queue the pointer from a0 (or whatever code_arg says).
    """
    if target_va is None:
        return []
    code_arg = spawn_code_arg_for(target_va, registry)
    if not code_arg or code_arg not in known_vals:
        return []
    uc_reg = _REG_NAME_TO_UC.get(code_arg)
    if uc_reg is None:
        return []
    code = emu.uc.reg_read(uc_reg) & 0xFFFFFFFF
    if not should_queue_target(code, code_ranges):
        return []
    if not looks_like_function_entry(emu.uc, code):
        return []
    # Ensure registry carries spawn metadata once we've matched via profile.
    spawn_name = registry.name_func(target_va)
    if registry.get_spawn_api(target_va) is None:
        registry.set_spawn_api(spawn_name, code_arg=code_arg)
    return [code]


def maybe_alias_caller_from_esp_log(
    emu, registry, caller_va: int, target_va: int | None, known_vals: set[str],
) -> str | None:
    """If this call is esp_log_write with a trusted tag pointer, name the caller.

    ESP-IDF: esp_log_write(level, tag, fmt, ...) — tag is a1. Only adopts a
    tag when the caller has no ROM/profile name yet and a1 is value-known
    (so we don't alias from a stale zero). First logtag wins per function.
    Returns the adopted tag, or None.
    """
    if target_va is None:
        return None
    if (target_va & 0xFFFFFFFF) not in _esp_log_write_vas():
        return None
    # Already has ROM / profile / prior logtag — leave it alone.
    if _alias_for_addr(caller_va, registry) is not None:
        return None
    if "a1" not in known_vals:
        return None
    tag_ptr = emu.uc.reg_read(UC_RISCV_REG_A1)
    raw = emu.read_cstr(tag_ptr, maxlen=40)
    if not raw:
        return None
    try:
        tag = raw.decode("ascii")
    except UnicodeDecodeError:
        return None
    if not _looks_like_log_tag(tag):
        return None
    name = registry.name_func(caller_va)
    if registry.set_func_alias(name, tag, source="logtag"):
        return tag
    return None


def func_display_name(registry, addr: int) -> str:
    """Name a call/entry address, folding in a real symbol when known.

    Prefer ESP-IDF ROM symbols (`rom_symbols.py`); otherwise target
    profile names (`KNOWN_FUNCS`, e.g. esp_log_write); otherwise a
    log-tag alias learned during a prior/current roadmap walk. Registers
    a note on the F-entry so the alias survives. ROM prototypes from
    `rom_abi.py` also set reads/writes from the header/ABI.
    """
    alias = _alias_for_addr(addr, registry)
    note = ""
    if alias:
        if is_rom_addr(addr):
            note = f"ROM: {alias}"
        elif rom_symbol_name(addr) is None and registry.get_func_alias(addr) == alias:
            # Learned from esp_log_write; note already added by set_func_alias.
            note = ""
        else:
            note = f"known: {alias}"
    name = registry.name_func(addr, note=note)
    # Persist profile/ROM names as alias_source so logtag won't overwrite later.
    if alias and note.startswith("ROM:"):
        registry.set_func_alias(name, alias, source="rom")
    elif alias and note.startswith("known:"):
        registry.set_func_alias(name, alias, source="known")
    # Persist spawn-API metadata from the profile (xTaskCreate, …).
    profile_spawn = _profile_spawn_code_arg(addr)
    if profile_spawn and registry.get_spawn_api(addr) is None:
        registry.set_spawn_api(name, code_arg=profile_spawn)
    io = rom_func_io(addr) if (alias and is_rom_addr(addr)) else None
    if io and io.get("source") in ("rom_header", "hardcoded"):
        registry.set_func_io(
            name,
            reads=io.get("reads") or [],
            writes=io.get("writes") or [],
            c=io.get("c"),
            source=io.get("source"),
            merge=False,  # header/ABI is authoritative over stale guesses
        )
    # Re-resolve in case logtag was set on this entry earlier in the session.
    alias = _alias_for_addr(addr, registry)
    return f"{name}({alias})" if alias else name


def _bare_func_name(display: str) -> str:
    """Strip optional `(alias)` from func_display_name output for registry lookup."""
    return display.split("(", 1)[0]


def _format_io_suffix(registry, name: str) -> str:
    """Compact `reads=[...] writes=[...]` trailer for function headers."""
    entry = registry.lookup(_bare_func_name(name))
    if not entry:
        return ""
    parts = []
    if entry.get("reads"):
        parts.append(f"reads={entry['reads']}")
    if entry.get("writes"):
        parts.append(f"writes={entry['writes']}")
    return ("  " + " ".join(parts)) if parts else ""


def _segment_ranges(emu) -> list[tuple[int, int]]:
    """Merged [start, end) VA ranges covered by the firmware image."""
    ranges = [(seg.addr, seg.addr + len(seg.data)) for seg in emu.img.segments]
    ranges.sort()
    merged: list[tuple[int, int]] = []
    for start, end in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def should_queue_target(addr: int, code_ranges: list[tuple[int, int]] | None = None) -> bool:
    """Worklist filter: skip non-functions, ROM leaves, and wild pointers.

    - addr 0 (and other null-ish targets) are almost always an unset
      register from a later-queued function that never got real caller
      args -- not a deliberate call to NULL.
    - Known ROM symbols are already named/annotated via rom_abi; walking
      them only burns max_functions on a blind `c.jr ra` stub page.
    - When code_ranges is provided (firmware segment spans), require the
      VA to fall inside one -- rejects bogus entries like 0x2000000 that
      otherwise poison preseeding.
    """
    if addr is None or addr < 0x1000:
        return False
    if is_rom_addr(addr):
        return False
    if code_ranges is not None and not any(start <= addr < end for start, end in code_ranges):
        return False
    return True


def _bytes_look_like_ascii_data(raw: bytes) -> bool:
    """True when `raw` is almost certainly a C string / message, not code.

    Catches false F-entries like F871 (`quad_psram\\0...`) where Capstone
    happily decodes printable ASCII as `c.lui` / similar.
    """
    if len(raw) < 4:
        return False
    sample = raw[:8]
    # Printable ASCII, NUL, or common whitespace — denser than real code.
    ok = sum(1 for b in sample if (0x20 <= b < 0x7F) or b in (0x00, 0x09, 0x0A, 0x0D))
    return ok >= 7


def looks_like_function_entry(uc, addr: int) -> bool:
    """True if `addr` looks like a function entry, not mid-body code.

    Used at call sites before promoting a target to an F-entry. ROM is
    always accepted (headers/symbols). App code must open with a common
    prologue shape — frame setup, ra spill, address formation, or an
    early branch — so a jalr into the middle of a callee (F787) is rejected.

    Bare `mv` is accepted only when the source is an argument register
    (`c.mv a3, a0` leaf shuffles). `c.mv a1, tp` and similar mid-body /
    desync openers (F889) are rejected — they otherwise become junk
    F-entries that wander into undecodable / FP-constant pools.
    """
    if is_rom_addr(addr):
        return True
    try:
        raw = bytes(uc.mem_read(addr, 8))
    except Exception:
        return False
    if _bytes_look_like_ascii_data(raw):
        return False
    insns = list(_MD.disasm(raw, addr))
    if not insns:
        return False
    insn = insns[0]
    mnem = insn.mnemonic
    op = insn.op_str
    bare = mnem[2:] if mnem.startswith("c.") else mnem
    if bare in ("addi", "addi16sp") and "sp" in op:
        return True
    if bare in ("swsp", "sw") and "ra" in op:
        return True
    if bare in ("li", "lui", "auipc", "movi") or mnem == "c.lui":
        return True
    if bare == "mv":
        parts = [p.strip() for p in op.split(",")]
        return len(parts) == 2 and parts[1] in _ARG_REG_SET
    if bare in ("beqz", "bnez", "beq", "bne", "bltz", "bgez", "bgtz", "blez"):
        return True
    return False


def looks_like_frame_prologue(uc, addr: int) -> bool:
    """Stricter than looks_like_function_entry: stack frame setup only.

    Used to spot inter-function tails (`j`/`c.j` into another F) without
    treating every internal block that opens with `c.li`/`c.mv` as a callee.
    """
    if is_rom_addr(addr):
        return True
    try:
        raw = bytes(uc.mem_read(addr, 8))
    except Exception:
        return False
    if _bytes_look_like_ascii_data(raw):
        return False
    insns = list(_MD.disasm(raw, addr))
    if not insns:
        return False
    insn = insns[0]
    mnem = insn.mnemonic
    op = insn.op_str
    bare = mnem[2:] if mnem.startswith("c.") else mnem
    if bare in ("addi", "addi16sp") and "sp" in op:
        return True
    if bare in ("swsp", "sw") and "ra" in op:
        return True
    return False


def is_external_tail(
    uc,
    from_va: int,
    to_va: int,
    func_va: int,
    code_ranges: list[tuple[int, int]] | None,
) -> bool:
    """True when an unconditional jump leaves this function for another entry."""
    if to_va is None or to_va == func_va:
        return False
    if is_rom_addr(to_va):
        return True
    if not should_queue_target(to_va, code_ranges):
        return False
    if not looks_like_frame_prologue(uc, to_va):
        return False
    # Backwards past our entry, or a long-range jump to a real frame setup.
    if to_va < func_va:
        return True
    return abs(to_va - from_va) >= 0x80


# Capstone RISC-V has no regs_access(); approximate reg def/use from
# op_str so app functions can accumulate reads/writes without a header.
_ARG_REG_SET = {f"a{i}" for i in range(8)}
_GPR_SET = set(_REG_NAME_TO_UC) - {"zero"}
_TOKEN_RE = re.compile(r"\b([a-z][a-z0-9]*)\b")
# Register-register / immediate producers (value can be trusted if sources are).
_ALU_IMM = {
    "mv", "li", "lui", "auipc",
    "addi", "add", "sub", "and", "or", "xor", "sll", "srl", "sra",
    "andi", "ori", "xori", "slli", "srli", "srai", "mul", "div", "rem",
    "mulh", "divu", "remu", "slt", "sltu", "slti", "sltiu", "movi",
}
# Loads: dest value comes from memory we do not model → always untrusted.
_MEM_LOADS = {"lw", "lh", "lb", "lhu", "lbu", "lwsp"}

# Prologue / address-rollup helpers (dump presentation; see tests).
_CALLEE_SAVED = {f"s{i}" for i in range(12)} | {"fp"}
_ADDR_ROLLUP_COMPLETE = frozenset({
    "addi", "add", "li", "mv",
})
# Skip tiny immediates / obvious non-pointers when rolling up hex.
_ROLLUP_MIN_ADDR = 0x3C000000


def _split_instr(instr: str) -> tuple[str, str]:
    parts = instr.split(None, 1)
    if not parts:
        return "", ""
    return parts[0], (parts[1] if len(parts) > 1 else "")


def is_prologue_insn(mnem: str, op_str: str) -> bool:
    """True for a typical RV32 frame-setup / arg-shuffle prologue insn."""
    if not mnem or mnem.startswith("cm.push"):
        return bool(mnem)
    bare = mnem[2:] if mnem.startswith("c.") else mnem
    if bare in ("addi", "addi16sp") and "sp" in op_str:
        return True
    if bare in ("swsp", "sw") and "sp" in op_str:
        # Spill ra / fp / s-regs to the frame.
        return any(r in op_str for r in ("ra", "fp", *{f"s{i}" for i in range(12)}))
    if bare == "mv":
        parts = [p.strip() for p in op_str.split(",")]
        if len(parts) == 2 and parts[0] in _CALLEE_SAVED and parts[1] in _ARG_REG_SET:
            return True
    return False


def prologue_prefix_len(insns: list[tuple[str, str]]) -> int:
    """How many leading (mnem, op_str) pairs are prologue."""
    n = 0
    for mnem, op_str in insns:
        if not is_prologue_insn(mnem, op_str):
            break
        n += 1
    return n


def format_prologue_meta(insns: list[tuple[str, str]]) -> str:
    """Summarize frame adj + saved regs from a prologue insn list."""
    frame = None
    saves: list[str] = []
    for mnem, op_str in insns:
        bare = mnem[2:] if mnem.startswith("c.") else mnem
        if bare in ("addi", "addi16sp") and "sp" in op_str:
            # addi sp, sp, -0x10  /  c.addi16sp sp, -0x40
            m = re.search(r",\s*(-?0x[0-9a-fA-F]+|-?\d+)\s*$", op_str)
            if m:
                frame = m.group(1)
        if bare in ("swsp", "sw") and "sp" in op_str:
            for tok in _TOKEN_RE.findall(op_str):
                if tok in ({"ra", "fp"} | _CALLEE_SAVED) and tok not in saves:
                    saves.append(tok)
        if bare == "mv":
            parts = [p.strip() for p in op_str.split(",")]
            if len(parts) == 2 and parts[0] in _CALLEE_SAVED and parts[0] not in saves:
                saves.append(parts[0])
    bits = []
    if frame is not None:
        bits.append(f"frame={frame}")
    if saves:
        bits.append("saves=" + ",".join(saves))
    return " ".join(bits)


def materialized_addr_note(emu, known_vals: set[str], mnem: str, op_str: str) -> str:
    """Roll up a just-completed address materialization into a dump comment.

    Only fires on completing forms (addi/li/mv/add) when the dest is in
    `known_vals`. Prefers C-string annotation; otherwise a hex pointer in
    app/ROM-ish ranges. Returns e.g. `; a1="/sdcard"` or `; a0=0x4201c260`.
    """
    if not mnem:
        return ""
    bare = mnem[2:] if mnem.startswith("c.") else mnem
    if bare not in _ADDR_ROLLUP_COMPLETE:
        return ""
    _reads, writes = _approx_reg_rw(mnem, op_str, _GPR_SET)
    if len(writes) != 1:
        return ""
    dest = next(iter(writes))
    if dest not in known_vals or dest in ("sp", "ra", "gp", "tp", "zero"):
        return ""
    uc_reg = _REG_NAME_TO_UC.get(dest)
    if uc_reg is None:
        return ""
    val = emu.uc.reg_read(uc_reg) & 0xFFFFFFFF
    if val == 0:
        return ""
    try:
        raw = emu.read_cstr(val, maxlen=_CALL_ARG_STR_MAXLEN)
    except Exception:
        raw = None
    if raw and _looks_like_annotatable_cstr(raw):
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError:
            text = None
        if text is not None:
            return f"; {dest}={_format_cstr_for_comment(text)}"
    if val < _ROLLUP_MIN_ADDR:
        return ""
    # Code / rodata / DRAM pointers — hex only (do not name new F-entries).
    if is_rom_addr(val) or val >= 0x3C000000:
        return f"; {dest}=0x{val:x}"
    return ""


def _approx_reg_rw(mnem: str, op_str: str, reg_set: set[str]) -> tuple[set[str], set[str]]:
    """Best-effort (reads, writes) among `reg_set` for one instruction.

    Destination is the first *operand*, not the first matching token — so
    `c.mv s1, a0` reads a0 (does not write it), while `addi a0, a1, 4`
    writes a0 and reads a1.
    """
    if mnem.startswith("c."):
        mnem = mnem[2:]
    # Split operands; strip mem syntax like `0(a1)` / `-0x730(a5)` down to regs.
    raw_parts = [p.strip() for p in op_str.split(",") if p.strip()]
    dest = raw_parts[0] if raw_parts else ""
    # For `8(sp)`-style first operands, dest register is inside parens —
    # those are stores/loads with implicit dest elsewhere; handle via mnem.
    dest_reg_m = re.match(r"([a-z0-9]+)$", dest)
    dest_reg = dest_reg_m.group(1) if dest_reg_m else None

    all_regs = set(_TOKEN_RE.findall(op_str)) & reg_set
    writes: set[str] = set()
    reads: set[str] = set(all_regs)

    if mnem in _ALU_IMM or mnem in _MEM_LOADS:
        if dest_reg in reg_set:
            writes.add(dest_reg)
            # Dest is written; only count as a read if it also appears as a source
            # (e.g. addi a0, a0, 1). Source operands are everything after dest.
            src = set(_TOKEN_RE.findall(",".join(raw_parts[1:]))) & reg_set
            reads = src
    elif mnem in ("sw", "sh", "sb", "swsp"):
        reads = all_regs
        writes = set()
    return reads, writes


def _jalr_base_reg(mnem: str, op_str: str) -> str | None:
    """rs1 that supplies the jalr/c.jalr target, as an ABI name."""
    if mnem == "c.jalr":
        reg = op_str.strip()
        return reg if reg in _REG_NAME_TO_UC else None
    if mnem == "jalr":
        parts = [p.strip() for p in op_str.split(",")]
        if len(parts) == 3 and parts[1] in _REG_NAME_TO_UC:
            return parts[1]
        if len(parts) == 2 and parts[0] in _REG_NAME_TO_UC:
            # jalr rs1, offset  (rd implicit/omitted in some prints)
            return parts[0]
    return None


# Not useful as forced callees — stack/global/thread/return pointers.
_KNOB_SKIP_REGS = frozenset({"sp", "gp", "tp", "ra", "zero", "fp"})


def indirect_knob_candidates(
    uc,
    known_vals: set[str],
    live_target: int | None,
    code_ranges: list[tuple[int, int]] | None,
) -> list[int]:
    """Prologue-valid call targets to force at an untrusted jalr site.

    Candidates are the live base (when it looks like an entry) plus any
    other known GPR whose value is already a queueable function entry —
    typically addresses formed by lui/auipc/addi in this function.
    """
    out: list[int] = []
    seen: set[int] = set()

    def consider(va: int | None) -> None:
        if va is None:
            return
        va &= 0xFFFFFFFE
        if va in seen:
            return
        if not should_queue_target(va, code_ranges):
            return
        # Knobs only force real frame setups — weak shapes (c.lui/li/mv)
        # match string literals in .rodata (see F871 / quad_psram).
        if not looks_like_frame_prologue(uc, va):
            return
        seen.add(va)
        out.append(va)

    consider(live_target)
    for reg_name in sorted(known_vals):
        if reg_name in _KNOB_SKIP_REGS:
            continue
        reg = _REG_NAME_TO_UC.get(reg_name)
        if reg is None:
            continue
        consider(uc.reg_read(reg))
    return out


def _approx_arg_reg_rw(mnem: str, op_str: str) -> tuple[set[str], set[str]]:
    """Arg-reg-only view for function reads/writes inference."""
    return _approx_reg_rw(mnem, op_str, _ARG_REG_SET)


def _walk_one_function(emu, func_va: int, registry, sentinel: int, max_insns: int,
                       code_ranges: list[tuple[int, int]] | None = None,
                       known_seed: set[str] | None = None):
    """Exhaust func_va's own reachable code in one Unicorn pass. Every
    call is skipped immediately (never walked into) -- its target gets
    named and returned in `discovered` for the caller to queue, but this
    function's own listing only ever contains ITS OWN instructions.
    Returns (lines, discovered_targets, done_reason)."""
    uc = emu.uc
    # Walk order may jump around (forced taken arms, deferred fallthroughs);
    # entries are sorted by VA before the listing is rendered.
    entries: list[list] = []  # [addr, instr, comment]
    documented: set[int] = set()
    pending_returns: list[int] = []
    discovered: set[int] = set()
    pending_condition: dict = {}  # deferred outcome for a naturally-executed conditional branch
    # Untaken / deferred arms to resume after the current Unicorn path ends
    # (unknown conditions must not let a stale zero pick a single arm).
    # Each entry is (addr, gpr_snapshot): a prior arm may already have run
    # the epilogue (restored sp / callee-saved regs), so mid-function
    # restarts must put architectural state back to the branch point.
    deferred_paths: deque[tuple[int, dict[int, int]]] = deque()
    deferred_queued: set[int] = set()
    # Entry-arg / return-reg interface inferred while walking (app code only;
    # ROM contracts come from headers and must not be overwritten here).
    defined_args: set[str] = set()
    required_reads: list[str] = []
    return_writes: set[str] = set()
    # Shadow value-fidelity for GPRs. Unicorn zeros untouched regs and
    # skipped calls never write a return into a0 -- so a live 0 is usually
    # stale, not a real observation. known_vals tracks regs with a
    # trustworthy value produced by THIS function's own instructions
    # (constants, or computed from other already-known regs). Entry args
    # and post-skip caller-saved regs start unknown unless a checkpoint
    # seed marks them. sp is seeded because CaveEmulator initializes it;
    # gp is known when a real ABI gp is installed.
    known_vals: set[str] = {"sp"}
    if uc.reg_read(UC_RISCV_REG_GP) != 0:
        known_vals.add("gp")
    if known_seed:
        known_vals.update(known_seed)

    def note_insn_io(mnem: str, op_str: str):
        arg_reads, arg_writes = _approx_arg_reg_rw(mnem, op_str)
        for r in sorted(arg_reads):
            if r not in defined_args and r not in required_reads:
                required_reads.append(r)
        defined_args.update(arg_writes)
        # Escaping results: a0/a1 written inside the function are the
        # RV32 return registers. Other aN writes are temporaries.
        return_writes.update(arg_writes & {"a0", "a1"})
        # Taint across all GPRs:
        # - memory loads → always unknown (BSS/heap/globals are not modeled)
        # - ALU/imm → known only if every GPR source is known
        bare = mnem[2:] if mnem.startswith("c.") else mnem
        reads, writes = _approx_reg_rw(mnem, op_str, _GPR_SET)
        if not writes:
            return
        if bare in _MEM_LOADS:
            known_vals.difference_update(writes)
        elif reads <= known_vals:
            known_vals.update(writes)
        else:
            known_vals.difference_update(writes)

    def note_call_clobber():
        # RISC-V caller-saved: after a call returns, a0-a7 are defined by
        # the callee (return / scratch) — subsequent uses are NOT entry reads.
        # But because we skip the callee, those live values are NOT known.
        # Callee-saved s-regs keep whatever knownness they had.
        defined_args.update(_ARG_REG_SET)
        known_vals.difference_update(_ARG_REG_SET)

    def queue_deferred(addr: int):
        if addr not in documented and addr not in deferred_queued:
            deferred_queued.add(addr)
            snap = {r: uc.reg_read(r) for r in _DEFER_SNAP_REGS}
            deferred_paths.append((addr, snap))

    def emit(addr: int, instr: str, comment: str = "") -> int:
        entries.append([addr, instr, comment])
        return len(entries) - 1

    def append_comment(entry_idx: int, extra: str):
        """Append to an entry's comment column (tab-separated render)."""
        extra = extra.strip()
        if not extra:
            return
        cur = entries[entry_idx][2]
        entries[entry_idx][2] = f"{cur} {extra}".strip() if cur else extra

    def render_lines() -> list[str]:
        """Tab-separated: address, instruction, optional ; comment.

        Labels omit @address because the next line is always that VA.
        Leading frame-setup is wrapped with `; .prologue` / `; .prologue_end`."""
        entries.sort(key=lambda e: e[0])
        # Prologue markup: address-contiguous prefix starting at func_va.
        prologue_n = 0
        prologue_meta = ""
        if entries and entries[0][0] == func_va:
            contig: list[tuple[str, str]] = []
            for i, (addr, instr, _c) in enumerate(entries):
                if i > 0 and addr - entries[i - 1][0] > 4:
                    break
                mnem, op = _split_instr(instr)
                if not is_prologue_insn(mnem, op):
                    break
                contig.append((mnem, op))
            prologue_n = len(contig)
            if prologue_n:
                prologue_meta = format_prologue_meta(contig)

        out: list[str] = []
        for i, (addr, instr, comment) in enumerate(entries):
            label = registry.data["label"].get(hex(addr))
            if label:
                out.append(f"{label['name']}:")
            if prologue_n and i == 0:
                out.append("; .prologue")
            if comment:
                out.append(f"0x{addr:x}\t{instr}\t{comment}")
            else:
                out.append(f"0x{addr:x}\t{instr}")
            if prologue_n and i + 1 == prologue_n:
                end = "; .prologue_end"
                if prologue_meta:
                    end = f"{end}  {prologue_meta}"
                out.append(end)
        return out

    def disasm_line(address: int) -> str:
        try:
            data = bytes(uc.mem_read(address, 4))
        except Exception:
            return "<unmapped>"
        insns = list(_MD.disasm(data, address))
        if not insns:
            return "<undecodable>"
        insn = insns[0]
        return f"{insn.mnemonic} {insn.op_str}".strip()

    def disasm_parts(address: int) -> tuple[str, str]:
        try:
            data = bytes(uc.mem_read(address, 4))
            insns = list(_MD.disasm(data, address))
            if insns:
                return insns[0].mnemonic, insns[0].op_str
        except Exception:
            pass
        return "", ""

    def condition_operands(address: int) -> list[tuple[str, int | None]]:
        """Sample branch operands for observation. A GPR is only reported
        when `known_vals` says this function itself produced a trustworthy
        value -- entry defaults, skipped-call returns, and anything derived
        from those are None (UNKNOWN), not the live Unicorn zero.
        Unrecognized names are also None."""
        try:
            data = bytes(uc.mem_read(address, 4))
            insns = list(_MD.disasm(data, address))
            if not insns:
                return []
            insn = insns[0]
            parts = [p.strip() for p in insn.op_str.split(",")]
            reg_parts = parts[:-1]  # last part is always the branch-target immediate
            result = []
            for p in reg_parts:
                reg = _REG_NAME_TO_UC.get(p)
                if reg is None:
                    result.append((p, None))
                elif p not in known_vals:
                    result.append((p, None))
                else:
                    result.append((p, uc.reg_read(reg) & 0xFFFFFFFF))
            return result
        except Exception:
            return []

    def record_and_format_condition(branch_addr: int, operands: list[tuple[str, int | None]]) -> tuple[str, bool]:
        """Persist every operand's value against a label for the
        BRANCH'S OWN address (the decision point itself -- distinct
        from name_label(edge.target), which names the destination) via
        registry.record_observation(), so repeated visits across future
        roadmap.py runs accumulate into a real invariant/variant
        classification over time, not just a single snapshot. Returns
        (human-readable "reg=val, ..." string, any_unknown)."""
        if not operands:
            return "", False
        branch_name = registry.name_label(branch_addr, note="conditional branch decision point")
        parts = []
        any_unknown = False
        for reg_name, val in operands:
            registry.record_observation(branch_name, reg_name, val)
            if val is None:
                any_unknown = True
                parts.append(f"{reg_name}=UNKNOWN")
            else:
                parts.append(f"{reg_name}={hex(val)}")
        return ", ".join(parts), any_unknown

    def hook(uc_, address, size, data):
        if pending_condition:
            # Resolve the outcome of the last naturally-executed
            # conditional branch: we've now arrived wherever real
            # execution actually went, so we know whether it was
            # taken (address == the branch's target) or not (anything
            # else, i.e. the branch's own fallthrough address).
            pc = pending_condition
            outcome = "taken" if address == pc["target"] else "not-taken"
            if pc.get("unknown"):
                append_comment(
                    pc["entry_idx"],
                    f"[condition: {pc['vals']} -> {outcome} "
                    f"(stale emu state; value(s) unknown)]",
                )
            else:
                append_comment(
                    pc["entry_idx"],
                    f"[condition observed: {pc['vals']} -> {outcome}]",
                )
            pending_condition.clear()

        while pending_returns and address == pending_returns[-1]:
            pending_returns.pop()

        edge = classify(uc, address)

        if edge.is_call:
            target = resolve_call_target(uc, address)
            mnem, op_str = disasm_parts(address)
            if mnem:
                note_insn_io(mnem, op_str)  # jalr base reg etc. may be an entry read

            # Promote a call target to an F-entry only when we trust it:
            # 1) jalr/c.jalr base reg must be known (not a loaded pointer)
            # 2) target bytes must look like a function prologue (not mid-body)
            # Untrusted (or junk-live) indirects fork via knobs: queue every
            # prologue-shaped candidate already visible in known register state.
            base_reg = _jalr_base_reg(mnem, op_str) if mnem else None
            indirect = base_reg is not None
            trusted_reg = (not indirect) or (base_reg in known_vals)

            def skip_call(comment: str | None = None, *, track_return: bool = False) -> None:
                if address not in documented:
                    documented.add(address)
                    emit(address, disasm_line(address), comment or "")
                note_call_clobber()
                if track_return:
                    pending_returns.append(address + edge.size)
                uc.reg_write(UC_RISCV_REG_PC, address + edge.size)

            # esp_log_write(level, tag, ...): adopt tag as caller alias when
            # the caller has no stronger name yet (see maybe_alias_caller_from_esp_log).
            logtag = maybe_alias_caller_from_esp_log(
                emu, registry, func_va, target, known_vals,
            )
            logtag_note = f" [logtag -> {logtag}]" if logtag else ""

            # xTaskCreate(pxTaskCode, …): queue the task entry from code_arg
            # (a0) — the OS invokes it, so it never appears as a call edge.
            spawn_codes = maybe_discover_spawn_code(
                emu, registry, target, known_vals, code_ranges,
            )
            spawn_bits: list[str] = []
            code_arg = spawn_code_arg_for(target, registry) if target else None
            for code_va in spawn_codes:
                discovered.add(code_va)
                code_name = func_display_name(registry, code_va)
                spawn_bits.append(
                    f"{code_arg or 'a0'} -> {code_name}@0x{code_va:x}"
                )
            spawn_note = f" [spawn {'; '.join(spawn_bits)}]" if spawn_bits else ""

            # Trusted a0..a3 holding printable C strings (paths, fmts, tags).
            # Computed before skip_call — note_call_clobber clears arg knownness.
            arg_str_note = format_call_arg_strings(emu, known_vals)
            call_notes = f"{logtag_note}{spawn_note}{arg_str_note}"

            if not indirect:
                if target is None:
                    skip_call(
                        f"; call target not resolvable{arg_str_note}",
                        track_return=True,
                    )
                    return
                if not looks_like_function_entry(uc, target):
                    skip_call(
                        f"; call to 0x{target:x} (no prologue; not queued as F)"
                        f"{call_notes}"
                    )
                    return
                name = func_display_name(registry, target)
                discovered.add(target)
                skip_call(f"; call to {name}@0x{target:x}{call_notes}")
                return

            # ROM leaf: name it, never queue, never invent knobs from
            # other regs (format-string pointers often look like c.lui).
            if target is not None and is_rom_addr(target):
                name = func_display_name(registry, target)
                skip_call(f"; call to {name}@0x{target:x}{call_notes}")
                return

            # Indirect: trusted single target, else force knob candidates.
            if (
                trusted_reg
                and target is not None
                and should_queue_target(target, code_ranges)
                and looks_like_function_entry(uc, target)
            ):
                name = func_display_name(registry, target)
                discovered.add(target)
                skip_call(f"; call to {name}@0x{target:x}{call_notes}")
                return

            knobs = indirect_knob_candidates(uc, known_vals, target, code_ranges)
            for cand in knobs:
                discovered.add(cand)
            if knobs:
                parts = [
                    f"{func_display_name(registry, c)}@0x{c:x}" for c in knobs
                ]
                live = f"live=0x{target:x}; " if target is not None else ""
                trust = "untrusted" if not trusted_reg else "no prologue"
                skip_call(
                    f"; indirect call via {base_reg} "
                    f"({trust}; {live}knobs: {', '.join(parts)}){arg_str_note}",
                    track_return=True,
                )
            elif target is None:
                skip_call(
                    f"; indirect call via {base_reg} "
                    f"(untrusted; target not resolvable; no knobs){arg_str_note}",
                    track_return=True,
                )
            else:
                trust = "untrusted" if not trusted_reg else "no prologue"
                skip_call(
                    f"; indirect call via {base_reg} "
                    f"({trust}; live=0x{target:x}; no knobs){arg_str_note}",
                    track_return=True,
                )
            return

        # Returns and indirect tails.
        mnem_here, op_here = disasm_parts(address)
        if mnem_here in ("c.jr", "jr", "ret"):
            base_reg = (
                "ra" if mnem_here == "ret"
                else (op_here.strip().split(",")[0] if op_here else "")
            )
            # Ordinary function return. End the path — do not follow `ra`.
            # Deferred mid-function restarts can otherwise restore a stale
            # stack ra (wrong sp after another arm's epilogue) and runaway
            # into unrelated code until the instruction cap.
            if base_reg == "ra":
                if mnem_here:
                    note_insn_io(mnem_here, op_here)
                if address not in documented:
                    documented.add(address)
                    emit(address, disasm_line(address))
                raise _FuncDone("returned via ra")
            if base_reg and base_reg in _REG_NAME_TO_UC:
                # Indirect tail (c.jr/jr rs1, rs1 != ra): same as an untrusted
                # jalr with no return — queue knobs, do not follow garbage.
                if mnem_here:
                    note_insn_io(mnem_here, op_here)
                reg = _REG_NAME_TO_UC[base_reg]
                live = uc.reg_read(reg) & 0xFFFFFFFE
                trusted_reg = base_reg in known_vals
                if (
                    trusted_reg
                    and should_queue_target(live, code_ranges)
                    and looks_like_function_entry(uc, live)
                ):
                    name = func_display_name(registry, live)
                    discovered.add(live)
                    if address not in documented:
                        documented.add(address)
                        emit(
                            address,
                            disasm_line(address),
                            f"; tail to {name}@0x{live:x}",
                        )
                    raise _FuncDone(f"tail to {name}@0x{live:x}")
                knobs = indirect_knob_candidates(uc, known_vals, live, code_ranges)
                for cand in knobs:
                    discovered.add(cand)
                if address not in documented:
                    documented.add(address)
                    if knobs:
                        parts = [
                            f"{func_display_name(registry, c)}@0x{c:x}" for c in knobs
                        ]
                        trust = "untrusted" if not trusted_reg else "no prologue"
                        emit(
                            address,
                            disasm_line(address),
                            f"; indirect tail via {base_reg} "
                            f"({trust}; live=0x{live:x}; knobs: {', '.join(parts)})",
                        )
                    else:
                        trust = "untrusted" if not trusted_reg else "no prologue"
                        emit(
                            address,
                            disasm_line(address),
                            f"; indirect tail via {base_reg} "
                            f"({trust}; live=0x{live:x}; no knobs)",
                        )
                raise _FuncDone(
                    f"indirect tail via {base_reg} at 0x{address:x} (live=0x{live:x})"
                )

        if edge.is_loop_closing and edge.target is not None:
            # Unconditional jump into another function's frame prologue is a
            # tail call (e.g. F517's `j` into F88) — queue it, don't walk in.
            if not edge.is_conditional and is_external_tail(
                uc, address, edge.target, func_va, code_ranges
            ):
                name = func_display_name(registry, edge.target)
                if should_queue_target(edge.target, code_ranges):
                    discovered.add(edge.target)
                if address not in documented:
                    documented.add(address)
                    mnem, op_str = disasm_parts(address)
                    if mnem:
                        note_insn_io(mnem, op_str)
                    emit(
                        address,
                        disasm_line(address),
                        f"; tail to {name}@0x{edge.target:x}",
                    )
                raise _FuncDone(f"tail to {name}@0x{edge.target:x}")

            # Label the destination the moment it's recognized as a
            # real control-flow target -- not just retroactively on
            # repeat (see STDLIB_OFFSETS.md: this was a real bug, found
            # tracing F50's loop by hand -- a loop's actual body entry
            # could go unlabeled while an incidental nearby address got
            # named instead, purely because IT happened to be the edge
            # that first detected a repeat).
            name = registry.name_label(edge.target, note=f"branch/loop target (edge at 0x{address:x})")

            mnem, op_str = disasm_parts(address)
            if mnem and address not in documented:
                note_insn_io(mnem, op_str)

            if edge.target in documented:
                if not edge.is_conditional:
                    if address not in documented:
                        documented.add(address)
                        emit(
                            address,
                            disasm_line(address),
                            f"; -> {name}@0x{edge.target:x} "
                            f"(already documented, unconditional -- no alternate direction)",
                        )
                    raise _FuncDone(
                        f"unconditional jump at 0x{address:x} targets already-documented {name}@0x{edge.target:x}")
                if address not in documented:
                    documented.add(address)
                    fallthrough = address + edge.size
                    operands = condition_operands(address) if edge.is_conditional else []
                    cond, _unknown = record_and_format_condition(address, operands)
                    comment = (
                        f"; -> {name}@0x{edge.target:x} (already documented, "
                        f"forcing fallthrough to 0x{fallthrough:x} instead)"
                    )
                    if cond:
                        comment += f" [condition: {cond} -- FORCED not-taken, real outcome not observed]"
                    emit(address, disasm_line(address), comment)
                uc.reg_write(UC_RISCV_REG_PC, address + edge.size)
                return
            else:
                if address not in documented:
                    documented.add(address)
                    if edge.is_conditional:
                        fallthrough = address + edge.size
                        operands = condition_operands(address)
                        cond, unknown = record_and_format_condition(address, operands)
                        # Always queue both arms: natural/forced execution
                        # only follows one, and a later hit on already-
                        # documented code can _FuncDone before the branch
                        # is revisited to force the other direction
                        # (e.g. delay-loop bgeu taken -> L4 -> fall into
                        # already-documented L3, never re-reaching bgeu).
                        queue_deferred(edge.target)
                        queue_deferred(fallthrough)
                        if unknown:
                            # Operand(s) are not trustworthy (entry args,
                            # skipped-call returns, or taint from those).
                            # Do not let a stale Unicorn zero choose the
                            # arm: take the branch so the target dumps in
                            # position; fallthrough stays queued.
                            comment = f"; -> {name}@0x{edge.target:x}"
                            if cond:
                                comment += (
                                    f" [condition: {cond} -- FORCED taken "
                                    f"(value(s) unknown); fallthrough "
                                    f"0x{fallthrough:x} queued]"
                                )
                            else:
                                comment += (
                                    f" [FORCED taken (value(s) unknown); "
                                    f"fallthrough 0x{fallthrough:x} queued]"
                                )
                            emit(address, disasm_line(address), comment)
                            uc.reg_write(UC_RISCV_REG_PC, edge.target)
                            return
                        entry_idx = emit(
                            address,
                            disasm_line(address),
                            f"; -> {name}@0x{edge.target:x}",
                        )
                        if cond:
                            pending_condition["entry_idx"] = entry_idx
                            pending_condition["target"] = edge.target
                            pending_condition["vals"] = cond
                            pending_condition["unknown"] = False
                    else:
                        emit(address, disasm_line(address), f"; -> {name}@0x{edge.target:x}")
                return

        if address in documented:
            raise _FuncDone(f"no new direction left at 0x{address:x} (already documented)")
        mnem, op_str = disasm_parts(address)
        line = disasm_line(address)
        # Capstone giving up mid-walk means PC left real code (constant
        # pool, wrong thumb, desynced RVC). Stop the path — continuing
        # invents FP/junk listings and insn-cap runaways (F889).
        if not mnem or line == "<undecodable>":
            documented.add(address)
            emit(address, line or "<undecodable>", "; decode desync -- abandoning path")
            raise _FuncDone(f"undecodable at 0x{address:x}")
        documented.add(address)
        note_insn_io(mnem, op_str)
        rollup = materialized_addr_note(emu, known_vals, mnem, op_str)
        emit(address, line, rollup)

    hook_handle = uc.hook_add(UC_HOOK_CODE, hook)

    def sentinel_stub(e):
        raise _FuncDone("returned cleanly to sentinel")
    emu.stub(sentinel, sentinel_stub)

    done_reason = None
    path_faults = 0
    try:
        path_starts: deque[tuple[int, dict[int, int] | None]] = deque([(func_va, None)])
        while path_starts:
            start, reg_snap = path_starts.popleft()
            if start != func_va and start in documented:
                continue
            if reg_snap is not None:
                for r, val in reg_snap.items():
                    uc.reg_write(r, val)
            # Path terminator: ignore any ra the snapshot restored.
            uc.reg_write(UC_RISCV_REG_RA, sentinel)
            known_vals.add("ra")
            known_vals.add("sp")
            try:
                uc.emu_start(start, 0, count=max_insns)
                done_reason = f"instruction cap ({max_insns}) reached"
            except _FuncDone as e:
                done_reason = e.reason
            except UcError as e:
                # Soft-fail: abandon this path only. Cold/garbage pointers
                # often hit UC_ERR_MAP on wrap addresses; other deferred
                # arms may still be walkable.
                path_faults += 1
                pc = uc.reg_read(UC_RISCV_REG_PC)
                if pc not in documented:
                    documented.add(pc)
                    try:
                        line = disasm_line(pc)
                    except Exception:
                        line = "<undecodable>"
                    emit(pc, line, f"; path fault: {e}")
                done_reason = (
                    f"UNICORN ERROR: {e} at pc=0x{pc:x}"
                    f" (path abandoned; continuing other arms)"
                )
            while deferred_paths:
                nxt, nxt_snap = deferred_paths.popleft()
                deferred_queued.discard(nxt)
                if nxt not in documented:
                    path_starts.append((nxt, nxt_snap))
        if path_faults and done_reason and "UNICORN ERROR" not in done_reason:
            done_reason = f"{done_reason}; {path_faults} path fault(s) earlier"
        elif path_faults > 1 and done_reason and "UNICORN ERROR" in done_reason:
            done_reason = f"{done_reason}; {path_faults} path fault(s) total"
    finally:
        uc.hook_del(hook_handle)

    # Persist observed interface for app functions only. ROM entries already
    # carry header/ABI contracts from func_display_name(); don't merge a
    # walk of the stub page over that.
    if not is_rom_addr(func_va) and (required_reads or return_writes):
        fname = registry.name_func(func_va)
        registry.set_func_io(
            fname,
            reads=required_reads or None,
            writes=sorted(return_writes) or None,
            source="observed",
            merge=True,
        )

    return render_lines(), discovered, done_reason


def build(entry_va: int, args=(0, 0, 0, 0, 0, 0, 0, 0), gp: int | None = None,
          max_insns_per_func: int = 50_000, max_functions: int = 40,
          firmware: str = "firmware.bin", registry=default_registry,
          sentinel: int = 0x9f000000, preseed: bool = True,
          checkpoint: dict | str | None = None):
    """Process entry_va's function, then every function discovered along
    the way, one at a time, each fully exhausted before moving to the
    next. Returns {func_va: (lines, done_reason)} in processing order.

    With preseed=True (default), the worklist is also filled with every
    app function already in the registry (address-sorted) so a resumed
    session interleaves across known regions instead of only BFS-ing
    outward from entry_va. New discoveries are inserted by VA into the
    remaining queue for the same spatial interleave.

    `checkpoint` is an optional path or loaded dict (see gerald.checkpoint)
    applied after each reset_state so deep dives start with realistic
    regs/memory; seeded regs are treated as value-known."""
    from gerald.checkpoint import (
        apply_checkpoint, format_provenance, load_checkpoint,
    )

    emu = CaveEmulator(firmware)
    uc = emu.uc

    ckpt = None
    if checkpoint is not None:
        ckpt = load_checkpoint(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        print(f"({format_provenance(ckpt)})")
        if gp is None and "gp" in ckpt:
            gp = ckpt["gp"]
        # CLI args default to zeros; prefer checkpoint a0..a7 when present.
        if args == (0, 0, 0, 0, 0, 0, 0, 0) and ckpt.get("regs"):
            args = tuple(ckpt["regs"].get(f"a{i}", 0) for i in range(8))

    def unmapped_hook(uc_, access, address, size, value, data):
        if access == UC_MEM_FETCH_UNMAPPED:
            ok = emu.map_ephemeral(address, b"\x82\x80" * (PAGE // 2))
        else:
            ok = emu.map_ephemeral(address, b"\x00" * PAGE)
        return bool(ok)
    uc.hook_add(UC_HOOK_MEM_UNMAPPED, unmapped_hook)
    uc.hook_add(UC_HOOK_INTR, lambda uc_, i, d: None)  # absorb CLIC CSR traps, see STDLIB_OFFSETS.md

    code_ranges = _segment_ranges(emu)

    # Seed FreeRTOS-style spawn APIs (xTaskCreate, …) into the registry so
    # call-site discovery can see them even before that VA is walked.
    with registry.deferred_saves():
        n_spawn = sync_known_spawn_apis(registry)
    if n_spawn:
        print(f"(synced {n_spawn} spawn API(s) from target profile)")

    # Entry always runs first; preseeded / discovered targets stay
    # address-sorted in the remainder so coverage spreads across the image.
    worklist: deque[int] = deque([entry_va])
    queued_or_done: set[int] = {entry_va}

    def enqueue(va: int) -> bool:
        """Queue an app function, keeping the remaining worklist sorted by VA."""
        if va in queued_or_done:
            return False
        if not should_queue_target(va, code_ranges) or not looks_like_function_entry(uc, va):
            queued_or_done.add(va)
            return False
        queued_or_done.add(va)
        i = 0
        while i < len(worklist) and worklist[i] < va:
            i += 1
        worklist.insert(i, va)
        return True

    if preseed:
        n_preseed = 0
        n_skipped = 0
        for va in registry.func_vas():
            if va == entry_va:
                queued_or_done.add(va)
                continue
            if not should_queue_target(va, code_ranges) or not looks_like_function_entry(uc, va):
                queued_or_done.add(va)
                n_skipped += 1
                continue
            if va not in queued_or_done:
                queued_or_done.add(va)
                worklist.append(va)  # func_vas() is sorted; entry stays at left
                n_preseed += 1
        if n_preseed or n_skipped:
            print(f"(preseeded {n_preseed} registry function(s)"
                  + (f", skipped {n_skipped} without prologue" if n_skipped else "")
                  + f"; entry 0x{entry_va:x} first, then by address)")

    results: dict[int, tuple[list[str], str]] = {}

    while worklist and len(results) < max_functions:
        func_va = worklist.popleft()
        name = func_display_name(registry, func_va)
        print(f"\n=== {name}@0x{func_va:x}{_format_io_suffix(registry, name)} ===")

        # Isolate each walk: restore firmware bytes + GPRs so a prior
        # function's stores/reg leftovers can't desync later disassembly.
        emu.reset_state(args=args, gp=gp)
        known_seed: set[str] | None = None
        if ckpt is not None:
            known_seed = apply_checkpoint(emu, ckpt)
        # Coalesce registry fsyncs across the walk *and* discovery naming
        # (each name_func used to rewrite a multi‑MB JSON file).
        with registry.deferred_saves():
            lines, discovered, done_reason = _walk_one_function(
                emu, func_va, registry, sentinel, max_insns_per_func,
                code_ranges=code_ranges, known_seed=known_seed,
            )
            for line in lines:
                print(line)
            # Re-resolve name: a walk may have learned an esp_log_write tag alias
            # after the header line was printed.
            name = func_display_name(registry, func_va)
            # App-code reads/writes are filled during the walk; re-resolve the
            # suffix so the done line shows the post-walk contract.
            print(f"--- {name} done: {done_reason} ({len(lines)} lines)"
                  f"{_format_io_suffix(registry, name)} ---")
            results[func_va] = (lines, done_reason)

            for target in discovered:
                # Always name (and attach ROM reads/writes) at discovery time,
                # even when we deliberately do not walk into the target.
                func_display_name(registry, target)
                enqueue(target)

    remaining = len(worklist)
    print(f"\n=== roadmap session done: {len(results)} function(s) processed"
          + (f", {remaining} still queued (max_functions reached)" if remaining else "") + " ===")
    return results


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("address", help="function entry VA, e.g. 0x42025eaa")
    for i in range(8):
        p.add_argument(f"--a{i}", default="0")
    from gerald.targets.default import GP_VALUE
    p.add_argument("--gp", default=hex(GP_VALUE))
    p.add_argument("--max-insns-per-func", type=int, default=50_000)
    p.add_argument("--max-functions", type=int, default=40)
    p.add_argument("--firmware", default="firmware.bin")
    p.add_argument("--preseed", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--checkpoint", default=None)
    ns = p.parse_args()
    entry = int(ns.address, 0)
    reg_args = tuple(int(getattr(ns, f"a{i}"), 0) for i in range(8))
    gp_val = int(ns.gp, 0)
    build(entry, args=reg_args, gp=gp_val, max_insns_per_func=ns.max_insns_per_func,
          max_functions=ns.max_functions, firmware=ns.firmware, preseed=ns.preseed,
          checkpoint=ns.checkpoint)
