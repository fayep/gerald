"""Unicorn-backed code map for x86-64 PE images (gerald's roadmap walker, x86-64 edition).

Same approach as gerald.roadmap: walk one function at a time, never
descend into calls (their targets are queued as functions of their own),
queue both arms of every conditional branch so a stale register can't
hide one, and stop a path when it reaches code this function already
covered. What differs on x86-64 Windows:

- Seeds come from the PE: .pdata function starts, exports, the entry
  point, and relocated pointers into code (vtables, function tables).
- Each queued arm carries a register snapshot taken at its branch, so it
  resumes with the values that led there rather than whatever the
  previous path left behind.
- Switch tables are executed, not pattern-matched: an indirect jmp that
  follows a bounds check (`cmp idx, N` + ja/jae/jb/jbe) re-runs the
  in-range arm once per index and reads where each one jumps.
- `lea reg, [rip+x]` landing in code records an address-taken function
  (callbacks, string-returning stubs with no .pdata entry).

The product is the set of guest block entries a translator needs ahead of
time: function starts, branch targets and fallthroughs, return sites
after calls, and resolved indirect targets, each with the reason it was
found.
"""
from __future__ import annotations

import bisect
import re
import struct
import sys
import time
from collections import deque
from dataclasses import dataclass, field

import capstone
from capstone import x86_const as cx
from unicorn import (
    UC_ARCH_X86, UC_HOOK_CODE, UC_HOOK_MEM_FETCH_UNMAPPED, UC_HOOK_MEM_READ_UNMAPPED,
    UC_ERR_EXCEPTION, UC_HOOK_MEM_WRITE_UNMAPPED, UC_MODE_64, UC_PROT_ALL, UC_PROT_EXEC, UC_PROT_READ, Uc, UcError,
)
from unicorn import x86_const as ux

from gerald.x86.pe import PE

PAGE = 0x1000
STACK_BASE, STACK_SIZE = 0x7FF0_0000_0000, 0x10_0000
TEB = 0x7FF1_0000_0000                     # gs base; TEB+0x30 self, +0x60 PEB
STUBS = 0x7FF2_0000_0000                   # import stubs and the return sentinel
SENTINEL = STUBS
MAX_EPHEMERAL = 512
MAX_SWITCH = 4096

# capstone register id -> unicorn register id (64-bit parents for writes)
_GPR64 = {
    cx.X86_REG_RAX: ux.UC_X86_REG_RAX, cx.X86_REG_RBX: ux.UC_X86_REG_RBX, cx.X86_REG_RCX: ux.UC_X86_REG_RCX,
    cx.X86_REG_RDX: ux.UC_X86_REG_RDX, cx.X86_REG_RSI: ux.UC_X86_REG_RSI, cx.X86_REG_RDI: ux.UC_X86_REG_RDI,
    cx.X86_REG_RBP: ux.UC_X86_REG_RBP, cx.X86_REG_RSP: ux.UC_X86_REG_RSP, cx.X86_REG_R8: ux.UC_X86_REG_R8,
    cx.X86_REG_R9: ux.UC_X86_REG_R9, cx.X86_REG_R10: ux.UC_X86_REG_R10, cx.X86_REG_R11: ux.UC_X86_REG_R11,
    cx.X86_REG_R12: ux.UC_X86_REG_R12, cx.X86_REG_R13: ux.UC_X86_REG_R13, cx.X86_REG_R14: ux.UC_X86_REG_R14,
    cx.X86_REG_R15: ux.UC_X86_REG_R15,
}
_PARENT = {}
for _w, _names in {
    cx.X86_REG_RAX: "eax ax al", cx.X86_REG_RBX: "ebx bx bl", cx.X86_REG_RCX: "ecx cx cl",
    cx.X86_REG_RDX: "edx dx dl", cx.X86_REG_RSI: "esi si sil", cx.X86_REG_RDI: "edi di dil",
    cx.X86_REG_RBP: "ebp bp bpl", cx.X86_REG_RSP: "esp sp spl",
}.items():
    _PARENT[_w] = _w
    for _n in _names.split():
        _PARENT[getattr(cx, f"X86_REG_{_n.upper()}")] = _w
for _i in range(8, 16):
    _w = getattr(cx, f"X86_REG_R{_i}")
    for _sfx in ("", "D", "W", "B"):
        _PARENT[getattr(cx, f"X86_REG_R{_i}{_sfx}")] = _w
_VOLATILE = [ux.UC_X86_REG_RAX, ux.UC_X86_REG_RCX, ux.UC_X86_REG_RDX, ux.UC_X86_REG_R8,
             ux.UC_X86_REG_R9, ux.UC_X86_REG_R10, ux.UC_X86_REG_R11]
_UC_TO_CS = {ux.UC_X86_REG_RCX: cx.X86_REG_RCX, ux.UC_X86_REG_RDX: cx.X86_REG_RDX, ux.UC_X86_REG_R8: cx.X86_REG_R8,
             ux.UC_X86_REG_R9: cx.X86_REG_R9, ux.UC_X86_REG_R10: cx.X86_REG_R10, ux.UC_X86_REG_R11: cx.X86_REG_R11}
_ARGS = [ux.UC_X86_REG_RCX, ux.UC_X86_REG_RDX, ux.UC_X86_REG_R8, ux.UC_X86_REG_R9]

_JCC = {"ja", "jae", "jb", "jbe", "je", "jne", "jg", "jge", "jl", "jle", "jo", "jno", "jp", "jnp",
        "js", "jns", "jrcxz", "jecxz", "loop", "loope", "loopne"}
_STOP = {"ret", "retf", "int3", "ud2", "hlt", "iretq", "syscall", "sysenter", "ud1", "ud0"}
# Intel TSX (transactional memory): like AVX-512, used only behind a CPUID check (tbb's lock elision), and a
# translator without it can't decode it
_TSX = {"xbegin", "xend", "xabort", "xtest"}
# instructions a user-mode program never runs: a walk that meets one is decoding data as code
_PRIVILEGED = {"sti", "cli", "hlt", "in", "out", "insb", "insw", "insd", "outsb", "outsw", "outsd", "lgdt", "lidt",
               "lldt", "ltr", "invd", "wbinvd", "rdmsr", "wrmsr", "clts", "swapgs", "sysret", "sysexit", "invlpg",
               "lmsw", "iretq", "iretd", "iret", "int1", "into"}
# in-range arm and index count for an unsigned bounds check `cmp idx, N` followed by...
_BOUND = {"ja": ("fall", 1), "jae": ("fall", 0), "jbe": ("taken", 1), "jb": ("taken", 0)}


# lea r64, [rip + disp32]
_LEA_RIP = re.compile(rb"[\x48\x4c]\x8d[\x05\x0d\x15\x1d\x25\x2d\x35\x3d](?=(....))", re.S)


class _Stop(Exception):
    pass


_LEGACY_PREFIXES = frozenset(b"\x66\x67\xf2\xf3\x2e\x36\x3e\x26\x64\x65\xf0")


def _extension(code: bytes) -> str:
    """The extension an instruction's encoding belongs to, by prefix: in 64-bit mode 0x62 is always EVEX
    (BOUND doesn't exist there) and 0x8F with a map select of 8 or more is XOP (POP r/m has reg 0, so map < 8)."""
    k = 0
    while k < len(code) and code[k] in _LEGACY_PREFIXES:
        k += 1
    if k + 1 >= len(code):
        return ""
    if code[k] == 0x62:
        return "AVX-512"
    if code[k] == 0x8F and code[k + 1] & 0x1F >= 8:
        return "XOP"
    return ""


@dataclass
class Insn:
    size: int
    mnem: str
    ops: str
    kind: str = ""          # call / jmp / jcc / stop / lea / cmp / ""
    imm: int | None = None  # direct target, or cmp immediate
    reg: int | None = None  # register operand (indirect target / cmp index), capstone id
    mem: tuple | None = None  # (base, index, scale, disp) for memory operands
    writes: frozenset | None = None  # registers written (parents; X86_REG_EFLAGS for the flags); None: unknown
    isa: str = ""           # "AVX-512" (EVEX) or "XOP": an extension the code needs that CPUID may not report
    tload: bool = False     # mov/movsxd r32, [base + idx*4 + disp]: a jump-table load (mem, reg = destination)


@dataclass
class Result:
    entries: dict[int, str] = field(default_factory=dict)      # rva -> primary reason (KIND_PRIORITY)
    kinds: dict[int, set[str]] = field(default_factory=dict)    # rva -> every reason it was reached for
    # return site rva -> (call site rva, how the call resolved: call/icall/import/unresolved, callee rva or None,
    #                     noreturn: the call ended the function's walk, so nothing may ever come back here)
    returns: dict[int, tuple[int, str, int | None, bool]] = field(default_factory=dict)
    functions: set[int] = field(default_factory=set)            # rvas walked as functions
    # entry rva -> rva of the function whose walk first reached it (reachability, not .pdata: also covers leaf
    # code with no unwind info, and entries a function reaches outside its own extent)
    owners: dict[int, int] = field(default_factory=dict)
    unresolved: dict[int, str] = field(default_factory=dict)    # indirect jmp/call sites we couldn't resolve
    switches: dict[int, int] = field(default_factory=dict)      # jmp site rva -> cases resolved
    faults: dict[str, int] = field(default_factory=dict)        # path-abandon reasons
    # entry rva -> the extension its block needs (AVX-512, XOP): code a CPU without it never runs, if the
    # program picks its paths by CPUID; a translator without it can't decode it either
    needs: dict[int, str] = field(default_factory=dict)
    isa_sites: dict[int, str] = field(default_factory=dict)    # instruction rva -> extension, as the walk met them
    translator: str = ""    # who decided the extension sites: a translator asked (fexcheck <features>), or encoding
    insns: int = 0
    # every code-to-code reference the walk resolved, as (site rva, kind, target rva): call, icall, tail, cond-tail,
    # tail-ptr, tail-indirect, lea, sweep (a call found by the gap sweep). <out>.returns keeps calls only, so a function
    # reached by a tail jump or whose address a lea loads had no recorded referrer; consumers walking the call graph
    # (what is reachable from what ran) need every kind. Relocated data pointers are added by the CLI from the PE.
    edges: set = field(default_factory=set)
    # instruction rva -> why it marks the walk as decoding something that isn't code: undecodable bytes, or an
    # instruction no user-mode program runs (sti, in, out, ...)
    bad_sites: dict[int, str] = field(default_factory=dict)
    # entry rva -> (reason, instruction rva): entries whose block decodes into an overlap (an instruction starting
    # inside another decoded instruction: two alignments of the same bytes, at most one of them real) or into a
    # bad site. A translator should not trust them inside a function's multiblock: their decode can disturb the
    # real blocks around them. Both alignments of an overlap are listed; which one is real is not decided here.
    suspect: dict[int, tuple[str, int]] = field(default_factory=dict)


# An address can be several kinds of entry at once (a return site that is also a branch target). Which one is
# reported as primary matters to consumers: the kinds a dispatcher can land on (calls, returns, switch cases,
# address-taken code) outrank plain intra-function control flow, which only ever arrives by a direct branch.
KIND_PRIORITY = ["function", "export", "icall", "call", "tail-indirect", "tail", "cond-tail", "switch-case", "lea",
                 "after-cpuid", "return-site", "branch", "fallthrough"]
_RANK = {k: i for i, k in enumerate(KIND_PRIORITY)}
LOOKUP_KINDS = frozenset(KIND_PRIORITY[:_RANK["return-site"] + 1])


def kind_rank(kind: str) -> int:
    """Lower is more significant; unknown kinds sit just above plain branches."""
    return _RANK.get(kind, _RANK["branch"] - 0.5)


class Walker:
    def __init__(self, pe: PE, max_insns: int = 200_000):
        self.pe, self.max_insns = pe, max_insns
        self.base, self.end = pe.base, pe.base + pe.size
        self.md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
        self.md.detail = True
        self.decoded: dict[int, Insn] = {}
        self.func_starts = set(pe.functions)
        self.frag_owner = {b: owner for b, (e, owner) in pe.fragments.items()}
        # sorted [begin, end, owner] ranges so "which function owns this address" is a bisect (from the PE)
        if not pe.ranges:
            pe.index_functions()
        self.rng = pe.ranges
        self.rng_begin = [r[0] for r in self.rng]
        self.owned: dict[int, list[tuple[int, int]]] = pe.chunks   # primary begin -> its .pdata ranges (with fragments)
        self.sweep_gaps = True
        self.addr_taken = pe.code_pointers()
        uc = self.uc = Uc(UC_ARCH_X86, UC_MODE_64)
        uc.mem_map(self.base, (pe.size + PAGE - 1) & ~(PAGE - 1), UC_PROT_ALL)
        uc.mem_write(self.base, pe.image)
        for s in pe.sections:   # code is read/execute only: a stray write mustn't change what we decode
            if s.executable:
                lo, hi = s.rva & ~(PAGE - 1), (s.rva + s.size + PAGE - 1) & ~(PAGE - 1)
                uc.mem_protect(self.base + lo, hi - lo, UC_PROT_READ | UC_PROT_EXEC)
        self.data_snapshot = [(self.base + s.rva, pe.image[s.rva:s.rva + s.size]) for s in pe.sections
                              if s.writable]
        uc.mem_map(STACK_BASE, STACK_SIZE)
        uc.mem_map(TEB, 0x10000)
        uc.mem_write(TEB + 0x30, struct.pack("<Q", TEB))
        uc.mem_write(TEB + 0x60, struct.pack("<Q", TEB + 0x8000))
        uc.msr_write(0xC0000101, TEB)   # IA32_GS_BASE
        # imports resolve to stub addresses; a call to one is an external call
        uc.mem_map(STUBS, 0x100000, UC_PROT_ALL)
        uc.mem_write(STUBS, b"\xc3" * 0x100000)
        self.stub_names = {}
        for i, (slot, name) in enumerate(sorted(pe.imports.items())):
            stub = STUBS + 16 * (i + 1)
            self.stub_names[stub] = name
            uc.mem_write(self.base + slot, struct.pack("<Q", stub))
        self.ephemeral: list[int] = []
        uc.hook_add(UC_HOOK_MEM_READ_UNMAPPED | UC_HOOK_MEM_WRITE_UNMAPPED, self._on_unmapped)
        uc.hook_add(UC_HOOK_MEM_FETCH_UNMAPPED, lambda *a: False)
        uc.hook_add(UC_HOOK_CODE, self._on_code)
        self.res = Result()
        self.tables: set[int] = set()    # self-relative jump tables a switch was read from: a lea to one isn't a function's
        self._lea_targets: set[int] | None = None
        self.mode = "walk"      # "walk" or "switch" (re-running a switch case: stop at the jmp)

    # ---------------------------------------------------------------- helpers
    def _on_unmapped(self, uc, access, address, size, value, data):
        if len(self.ephemeral) >= MAX_EPHEMERAL or address >= 1 << 47:
            return False
        page = address & ~(PAGE - 1)
        try:
            uc.mem_map(page, PAGE)
        except UcError:
            return False
        self.ephemeral.append(page)
        return True

    def _reset_memory(self):
        for page in self.ephemeral:
            self.uc.mem_unmap(page, PAGE)
        self.ephemeral.clear()
        for va, data in self.data_snapshot:
            self.uc.mem_write(va, data)

    def owner(self, rva: int) -> int | None:
        """The function (.pdata primary begin) whose range contains rva."""
        import bisect
        i = bisect.bisect_right(self.rng_begin, rva) - 1
        if i >= 0:
            b, e, o = self.rng[i]
            if b <= rva < e:
                return o
        return None

    def decode(self, va: int) -> Insn | None:
        ins = self.decoded.get(va)
        if ins is not None:
            return ins
        try:
            code = bytes(self.uc.mem_read(va, 16))
        except UcError:
            return None
        i = next(self.md.disasm(code, va, 1), None)
        if i is None:
            return None
        ins = Insn(i.size, i.mnemonic, i.op_str)
        ins.isa = _extension(code) or ("TSX" if i.mnemonic in _TSX else "") or \
            ("AVX-512" if i.mnemonic[0] == "k" else "")   # opmask ops (kmovd, kxorw, ktestb): VEX, no 0x62 prefix
        try:
            ins.writes = frozenset(_PARENT.get(r, r) for r in i.regs_access()[1])
        except capstone.CsError:
            pass
        m = i.mnemonic
        if m == "call" or m == "jmp" or m in _JCC:
            ins.kind = "call" if m == "call" else "jmp" if m == "jmp" else "jcc"
            if i.operands:
                op = i.operands[0]
                if op.type == cx.X86_OP_IMM:
                    ins.imm = op.imm
                elif op.type == cx.X86_OP_REG:
                    ins.reg = op.reg
                elif op.type == cx.X86_OP_MEM:
                    ins.mem = (op.mem.base, op.mem.index, op.mem.scale, op.mem.disp, op.mem.segment)
        elif m in _STOP or (m == "int" and i.op_str in ("0x29", "0x2c")):
            ins.kind = "stop"
        elif m == "lea" and len(i.operands) == 2 and i.operands[1].mem.base == cx.X86_REG_RIP:
            ins.kind = "lea"
            ins.imm = va + i.size + i.operands[1].mem.disp
        elif m in ("mov", "movsxd") and len(i.operands) == 2 and i.operands[1].type == cx.X86_OP_MEM \
                and i.operands[1].size == 4 and i.operands[1].mem.scale == 4 and i.operands[1].mem.index \
                and i.operands[1].mem.base not in (0, cx.X86_REG_RIP) and i.operands[0].reg in _PARENT:
            ins.tload = True
            op = i.operands[1]
            ins.reg = i.operands[0].reg
            ins.mem = (op.mem.base, op.mem.index, op.mem.scale, op.mem.disp, op.mem.segment)
        elif m == "cmp" and len(i.operands) == 2 and i.operands[0].type == cx.X86_OP_REG \
                and i.operands[1].type == cx.X86_OP_IMM and i.operands[0].reg in _PARENT:
            ins.kind = "cmp"
            ins.reg, ins.imm = i.operands[0].reg, i.operands[1].imm
        self.decoded[va] = ins
        return ins

    def _reg(self, capreg: int) -> int | None:
        if capreg == cx.X86_REG_RIP:
            return None
        p = _PARENT.get(capreg, capreg)
        u = _GPR64.get(p)
        return self.uc.reg_read(u) if u is not None else None

    def _target(self, va: int, ins: Insn) -> tuple[int | None, str]:
        """Live value of an indirect call/jmp operand: (target va, how)."""
        if ins.reg is not None:
            return self._reg(ins.reg), "reg"
        if ins.mem is not None:
            base, index, scale, disp, seg = ins.mem
            if seg != 0:
                return None, "seg"
            ea = disp
            if base == cx.X86_REG_RIP:
                ea += va + ins.size
            elif base:
                b = self._reg(base)
                if b is None:
                    return None, "base"
                ea += b
            if index:
                x = self._reg(index)
                if x is None:
                    return None, "index"
                ea += x * scale
            ea &= (1 << 64) - 1
            try:
                return struct.unpack("<Q", self.uc.mem_read(ea, 8))[0], "rip-mem" if base == cx.X86_REG_RIP else "mem"
            except UcError:
                return None, "unreadable"
        return None, "?"

    def lea_targets(self) -> set[int]:
        """Every va a rip-relative lea in the code refers to, found by its bytes (so before any walk gets there; a
        match inside another instruction adds a stray one)."""
        if self._lea_targets is None:
            self._lea_targets = {self.base + lo + m.end() + 4 + struct.unpack("<i", m.group(1))[0]
                                 for lo, hi in self.pe.code_ranges()
                                 for m in _LEA_RIP.finditer(self.pe.image[lo:hi])}
        return self._lea_targets

    def add_entry(self, va: int, why: str):
        if self.base <= va < self.end and self.pe.is_code(va - self.base):
            rva = va - self.base
            self.res.kinds.setdefault(rva, set()).add(why)
            if why == "function":
                self.res.owners[rva] = rva     # a function owns itself, even if a caller's walk saw it first
            elif getattr(self, "st", None) is not None:
                self.res.owners.setdefault(rva, self.st.func - self.base)
            cur = self.res.entries.get(rva)
            if cur is None or kind_rank(why) < kind_rank(cur):
                self.res.entries[rva] = why

    def plausible_function(self, va: int) -> bool:
        """An indirect/address-taken target we're willing to queue as a function."""
        if not (self.base <= va < self.end):
            return False
        rva = va - self.base
        if not self.pe.is_code(rva):
            return False
        return rva in self.func_starts or rva in self.addr_taken or rva in self.pe.exports \
            or self.owner(rva) is None   # leaf code with no .pdata entry (stubs)

    # ---------------------------------------------------------------- the hook
    def _on_code(self, uc, va, size, _):
        if self.mode == "switch":
            if va == self.sw_jmp:
                raise _Stop("case")
            self.sw_n += 1
            ins = self.decode(va)
            if ins is not None and ins.kind == "jmp" and ins.imm is None:
                # another switch on the way (a case of an outer switch that dispatches again on the same index,
                # exe+0x2bf77e8 -> 0x2bf780a): follow it with this index's registers, so the inner switch sees
                # exactly the indices whose outer case leads to it
                t, _ = self._target(va, ins)
                if t is None or not self.in_function(t, self.st.func):
                    raise _Stop("left")
                uc.reg_write(ux.UC_X86_REG_RIP, t)
            return
        st = self.st
        if va >= STUBS:
            raise _Stop("sentinel" if va == SENTINEL else "external")
        if va in st.done:
            raise _Stop("joined")
        st.done.add(va)
        self.res.insns += 1
        if not self.pe.is_code(va - self.base):
            raise _Stop("non-code")    # ran off the end of .text, or a branch into data
        ins = self.decode(va)
        if ins is None:
            self.res.bad_sites.setdefault(va - self.base, "undecodable")
            raise _Stop("undecodable")
        if ins.mnem in _PRIVILEGED:
            self.res.bad_sites.setdefault(va - self.base, f"privileged {ins.mnem}")
        if ins.isa:
            self.res.isa_sites[va - self.base] = ins.isa
        if ins.writes is None:
            st.consts.clear()
        elif ins.writes:
            for r in ins.writes:
                st.consts.pop(r, None)
            if ins.kind == "lea" and len(ins.writes) == 1:
                st.consts[next(iter(ins.writes))] = ins.imm     # a rip-relative address: fixed at link time
        k = ins.kind
        nxt = va + ins.size
        if ins.tload:
            b = self._reg(ins.mem[0])
            if b is not None:
                st.last_load = (va, b + ins.mem[3], b, ins.mnem == "movsxd", _PARENT[ins.reg])
        if not k:
            # a compare holds for the jcc after it until something writes the flags or the compared register:
            # compilers schedule other work between them (clang: `cmp eax, 16; mov [rsp+x], r10; ja default`)
            if st.last_cmp and (ins.writes is None or cx.X86_REG_EFLAGS in ins.writes
                                or _PARENT[st.last_cmp[0]] in ins.writes):
                st.last_cmp = None
            if ins.mnem == "and":
                # `and idx, 2^k - 1` bounds a switch as a cmp + ja does (MSVC, for a table indexed by a bit field)
                regname, _, imm = ins.ops.partition(", ")
                reg = getattr(cx, "X86_REG_" + regname.strip().upper(), None)
                try:
                    m = int(imm, 0)
                except ValueError:
                    m = None
                if reg in _PARENT and m is not None and 0 < m < MAX_SWITCH and m & (m + 1) == 0:
                    st.bounds[nxt] = (reg, m + 1, uc.context_save())
            if ins.mnem == "cpuid":
                self.add_entry(nxt, "after-cpuid")   # FEX ends a block at cpuid
            if ins.mnem.startswith("rep"):
                # a rep string op: Unicorn calls this hook once per repetition, and the second looks like a join,
                # which ended the path here whenever the made-up count was over 1 (exe+0x4d839e9). Its memory
                # effect on made-up data doesn't matter: run it as finished (count 0) and go on
                uc.reg_write(ux.UC_X86_REG_RCX, 0)
                uc.reg_write(ux.UC_X86_REG_RIP, nxt)
            return
        if k == "cmp":
            st.last_cmp = (ins.reg, ins.imm)
            return
        if k == "lea":
            t = ins.imm
            if self.base <= t < self.end and self.pe.is_code(t - self.base) and self.plausible_function(t):
                self._found(st, va, t, "lea")
            st.last_cmp = None
            return
        if k == "stop":
            raise _Stop(ins.mnem)
        if k == "jcc":
            t = ins.imm
            cmp, st.last_cmp = st.last_cmp, None
            if t is None:
                raise _Stop("jcc?")
            if not self.in_function(t, st.func):
                self._found(st, va, t, "cond-tail")
            else:
                self.add_entry(t, "branch")
                st.queue(t, uc)
            self.add_entry(nxt, "fallthrough")
            st.queue(nxt, uc)
            bound = _BOUND.get(ins.mnem)
            if cmp and bound:
                arm = t if bound[0] == "taken" else nxt
                n = (cmp[1] & 0xFFFFFFFF) + bound[1]
                if 0 < n <= MAX_SWITCH:
                    st.bounds[arm] = (cmp[0], n, uc.context_save())
            return
        st.last_cmp = None
        if k == "call":
            if ins.imm is not None:
                t, how = ins.imm, "call"
            else:
                t, how = self._target(va, ins)
                if t in self.stub_names:
                    how = "import"
                elif t is not None and self.plausible_function(t):
                    how = "icall"
                else:
                    self.res.unresolved.setdefault(va - self.base, f"call {ins.ops} ({how}, live={t:#x})" if t is not None else f"call {ins.ops} ({how})")
                    t = None
            if t is not None and how != "import":
                self._found(st, va, t, how)
            # skip the callee: execution resumes at the return site with the volatile registers unknown
            self.add_entry(nxt, "return-site")
            noreturn = self.owner(nxt - self.base) not in (None, st.owner) or nxt - self.base in self.func_starts
            if self.base <= nxt < self.end:
                self.res.returns[nxt - self.base] = (va - self.base, how if t is not None or how == "import" else "unresolved",
                                                     t - self.base if t is not None and self.base <= t < self.end else None,
                                                     noreturn)
            if noreturn:
                raise _Stop("call-at-end")   # noreturn call as the last instruction of the function
            # the callee isn't run, so the volatile registers are unknown after it, except a link-time constant:
            # MSVC's whole-program register allocation keeps one (the image base from `lea r9, [rip - x]`,
            # exe+0x4cc10ac) across a call it knows leaves the register alone. Anything else is cleared: kept
            # leftovers, even pointers into the image, reached memory and then indirect calls mid-instruction
            for r in _VOLATILE:
                if r == ux.UC_X86_REG_RAX or st.consts.get(_UC_TO_CS.get(r)) != uc.reg_read(r):
                    uc.reg_write(r, 0)
            uc.reg_write(ux.UC_X86_REG_RIP, nxt)
            return
        # jmp
        if ins.imm is not None:
            t = ins.imm
            if not self.in_function(t, st.func):
                self._found(st, va, t, "tail")
                raise _Stop("tail")
            self.add_entry(t, "branch")
            if t in st.done:
                raise _Stop("joined")
            return
        t, how = self._target(va, ins)
        if t in self.stub_names:
            raise _Stop("tail-import")
        if t is not None and self.base <= t < self.end and self.in_function(t, st.func) and t != st.func:
            # an intra-function indirect jump: a switch. Enumerate it if a bounds check led here.
            st.switch_at = va
            raise _Stop("switch")
        ld = st.last_load
        if ins.reg is not None and ld is not None and 0 < va - ld[0] < 0x40 and _PARENT.get(ins.reg) == ld[4]:
            # a register loaded from a jump table just before (no bounds check: the index's range comes from its
            # type or an earlier check, exe+0x24bd0ba): a switch, whose cases are read from the table
            st.switch_at = va
            raise _Stop("switch")
        if t is not None and how == "rip-mem" and self.plausible_function(t):
            self._found(st, va, t, "tail-ptr")
            raise _Stop("tail")
        # a bounds check nearby makes it a switch only if the jmp can index a table: a register, or memory with an
        # index register. `jmp [rax + 0x2c0]` after an unrelated compare is a virtual tail call, not a switch
        if st.bounds_for_jmp(va) is not None and (ins.reg is not None or (ins.mem is not None and ins.mem[1])):
            st.switch_at = va
            raise _Stop("switch")
        if t is not None and self.plausible_function(t):
            self._found(st, va, t, "tail-indirect")
            raise _Stop("tail")
        self.res.unresolved.setdefault(va - self.base, f"jmp {ins.ops} ({how}, live={t:#x})" if t is not None else f"jmp {ins.ops} ({how})")
        raise _Stop("indirect-jmp")

    def _found(self, st, site: int, t: int, how: str):
        """A target the walk resolved from the instruction at va `site`: queue it and record the edge."""
        st.found.append((t, how))
        if self.base <= t < self.end and self.pe.is_code(t - self.base):
            self.res.edges.add((site - self.base, how, t - self.base))
        elif self.base <= t < self.end:   # e.g. a "call" into .rdata: never walked, so not an edge between code
            self.res.faults[f"{how} into non-code"] = self.res.faults.get(f"{how} into non-code", 0) + 1

    def in_function(self, va: int, func: int) -> bool:
        if not (self.base <= va < self.end):
            return False
        rva = va - self.base
        if rva in self.func_starts and va != func:
            return False
        # compared by owner, not with func itself: a walk that starts inside a function (an indirect call on made-up data)
        # would otherwise take each of its branches for a tail call to a function of its own
        return self.owner(rva) == self.owner(func - self.base)

    # ---------------------------------------------------------------- switches
    def _enumerate_switch(self, st, jmp_va: int):
        found = st.bounds_for_jmp(jmp_va)
        ins = self.decoded[jmp_va]
        scanned = self._scan_table(st, jmp_va, ins, found[1][1] if found else None)
        if found is None:
            if not scanned:
                self.res.unresolved.setdefault(jmp_va - self.base, "switch with no bounds check")
                return
            self.res.switches[jmp_va - self.base] = len(scanned)
            ctx = self.uc.context_save()
            for t in scanned:
                self.add_entry(t, "switch-case")
                st.queue(t, None, ctx)
            return
        arm, (capreg, n, ctx) = found
        u = _GPR64[_PARENT[capreg]]
        # each case resumes with the registers it had at the jmp, not those at the bounds check: what runs between
        # the two (MSVC's `lea r11, [image base]` for the table) must reach the case code, or a second switch there,
        # through the same register, enumerates against a stale base and finds nothing
        targets: dict[int, object] = {}
        raw = set()          # every target any index produced, in the function or not
        reached = 0          # indices that reached the jmp at all
        self.mode, self.sw_jmp, self.sw_n = "switch", jmp_va, 0
        try:
            for i in range(n):
                self.uc.context_restore(ctx)
                self.uc.reg_write(u, i)
                if not self._run_to_jmp(arm, 256):
                    continue
                t, _ = self._target(jmp_va, ins)
                raw.add(t)
                reached += 1
                if t is not None and self.in_function(t, st.func) and t not in targets:
                    targets[t] = self.uc.context_save()
        finally:
            self.mode = "walk"
        if reached == n and len(raw) > 1:
            # every index reached the jmp and they lead to different places: that is the whole switch. The count bounds
            # the index, not the table, when a byte table maps one to the other (MSVC, exe+0x35dc7dd in Wanderer: 157
            # indices, 4 slots, then the byte table), and reading n slots took cases from what follows
            scanned = []
        jctx = None
        for t in scanned:             # cases the table holds that no index reached (the index copied before
            if t not in targets:      # the bounds check, exe+0x429a5a0: varying the checked register changes nothing)
                jctx = jctx or self.uc.context_save()
                targets[t] = jctx
        self.res.switches[jmp_va - self.base] = len(targets)
        if not targets:
            if reached == 0:
                self.res.unresolved.setdefault(jmp_va - self.base, f"switch: no index of {n} reached the jmp "
                                                                   f"from its bounds check")
            elif reached > 1 and len(raw) == 1:
                # the target doesn't depend on the index: an indirect tail jump that happens to follow a compare
                self.res.switches.pop(jmp_va - self.base, None)
                self.res.unresolved.setdefault(jmp_va - self.base, f"jmp {ins.ops} (indirect; target independent of "
                                                                   f"the bounds check before it, so not a switch)")
            else:
                # indices lead to different places, none in the function: a table we read wrongly
                self.res.unresolved.setdefault(jmp_va - self.base, f"switch: no case of {n} resolved")
        for t, case_ctx in targets.items():
            self.add_entry(t, "switch-case")
            st.queue(t, None, case_ctx)

    def _scan_table(self, st, jmp_va: int, ins, n: int | None) -> list[int]:
        """The cases a jump table holds, read from the table the walk saw loaded just before this jmp (MSVC: base +
        rva entries; clang: table + signed offsets). n entries when a bounds check gave the count, else until an
        entry leads out of the function or off code (at most MAX_SWITCH).

        clang puts a function's tables back to back, each relative to itself. Read against this table's base, the next
        one's entries are wrong by the distance between them, mostly mid-instruction, and in code without .pdata
        nothing else ends the table: without a count it ends where another lea's target begins (Wanderer's ISPC code,
        exe+0x2bc726)."""
        ld = st.last_load
        if ld is None or ins.reg is None or not 0 < jmp_va - ld[0] < 0x40 or _PARENT.get(ins.reg) != ld[4]:
            return []
        _, table, base, signed, _ = ld
        out = []
        # only without a count: a bounds check's count is the table's, and a lea target found by its bytes (one inside
        # another instruction too) could only cut real cases off it
        others = self.lea_targets() if table == base and not n else ()
        for k in range(n if n else MAX_SWITCH):
            if k and table + 4 * k in others:
                break
            try:
                e = struct.unpack("<i" if signed else "<I", bytes(self.uc.mem_read(table + 4 * k, 4)))[0]
            except UcError:
                break
            t = (base + e) & 0xFFFFFFFFFFFFFFFF
            if not (self.base <= t < self.end and self.pe.is_code(t - self.base) and self.in_function(t, st.func)):
                break
            if t not in out:
                out.append(t)
        if out and table == base:
            self.tables.add(table)     # only once a jmp goes through it: made-up data also loads through code pointers
        return out

    def _run_to_jmp(self, start: int, budget: int) -> bool:
        """Run a switch index from its bounds check to the jmp (switch mode). An instruction Unicorn can't run (AVX
        it lacks, a divide by made-up zero) is stepped over as in the walk, or ISPC/clang code, which computes
        vectors between the check and the jmp, resolves no case at all. False if the jmp isn't reached."""
        pc = start
        while budget > 0:
            self.sw_n = 0
            try:
                self.uc.emu_start(pc, 0, count=budget)
                if self.sw_n >= budget:
                    return False      # the budget ran out before the jmp
            except _Stop as e:
                return str(e) == "case"
            except UcError:
                pass
            budget -= max(self.sw_n, 1)
            pc = self.uc.reg_read(ux.UC_X86_REG_RIP)
            ins = self.decode(pc)
            if ins is None or ins.kind or not self.base <= pc < self.end:
                return False
            pc += ins.size
        return False

    # ---------------------------------------------------------------- per function
    def walk_function(self, func: int) -> list[tuple[int, str]]:
        """Walk the function at va `func`; returns targets found (to queue as functions)."""
        st = _FuncState(self, func)
        self.st = st
        uc = self.uc
        uc.reg_write(ux.UC_X86_REG_RSP, STACK_BASE + STACK_SIZE - 0x2000 - 8)
        uc.mem_write(STACK_BASE + STACK_SIZE - 0x2000 - 8, struct.pack("<Q", SENTINEL))
        for r in _VOLATILE + [ux.UC_X86_REG_RBX, ux.UC_X86_REG_RSI, ux.UC_X86_REG_RDI, ux.UC_X86_REG_RBP,
                              ux.UC_X86_REG_R12, ux.UC_X86_REG_R13, ux.UC_X86_REG_R14, ux.UC_X86_REG_R15]:
            uc.reg_write(r, 0)
        uc.reg_write(ux.UC_X86_REG_EFLAGS, 0x202)
        self.add_entry(func, "function")
        self.res.functions.add(func - self.base)
        paths = deque([(func, None)])
        while True:
            while paths:
                start, ctx = paths.popleft()
                if start in st.done:
                    continue
                if ctx is not None:
                    uc.context_restore(ctx)
                st.switch_at = None
                st.consts.clear()           # a path resumed from saved registers: nothing known to be a constant
                st.last_load = None
                skips = 0
                while True:
                    try:
                        n0 = self.res.insns
                        uc.emu_start(start, 0, count=self.max_insns)
                        why = "insn-cap"
                        if self.res.insns - n0 < self.max_insns:
                            # Unicorn returns as if done when the guest raises a CPU exception (a divide by a zero
                            # the walk's made-up data produced): without this the rest of the path is lost, and how
                            # much of a function is walked depends on the data earlier walks left in memory
                            raise UcError(UC_ERR_EXCEPTION)
                    except _Stop as e:
                        why = str(e)
                    except UcError as e:
                        why = f"uc:{e}"
                        # a bad pointer or an instruction Unicorn lacks: step over that one instruction
                        # (its data result is lost, the control flow after it isn't)
                        pc = uc.reg_read(ux.UC_X86_REG_RIP)
                        ins = self.decode(pc)
                        if ins is not None and not ins.kind and skips < 4096 and self.base <= pc < self.end:
                            skips += 1
                            key = "skipped " + (ins.mnem if "INSN" in why else ins.mnem + " (cpu exception)"
                                                if "EXCEPTION" in why else "mem")
                            self.res.faults[key] = self.res.faults.get(key, 0) + 1
                            st.done.discard(pc)      # the hook marked it before Unicorn failed
                            st.done.add(pc)
                            start = pc + ins.size
                            if start in st.done:
                                why = "joined"
                            else:
                                continue
                    break
                if why.startswith("uc:") or why in ("undecodable", "insn-cap"):
                    self.res.faults[why] = self.res.faults.get(why, 0) + 1
                if st.switch_at is not None:
                    self._enumerate_switch(st, st.switch_at)
                paths.extend(st.pending)
                st.pending.clear()
            if not st.pending:
                break
        if self.sweep_gaps:
            self._sweep_gaps(st)
        if len(self.ephemeral) > MAX_EPHEMERAL // 2:
            self._reset_memory()
        return st.found

    def _sweep_gaps(self, st: "_FuncState"):
        """Return sites in the parts of the function the emulated walk never reached (it stops a path at an
        instruction cap, an unmapped fetch, ...). Decode each unwalked gap linearly from the end of the walked
        instruction before it, which is an instruction boundary, and record the address after every call as a
        return site, annotated 'sweep'. Bytes that are really data (a switch table) can add a spurious entry,
        never lose one."""
        owner = st.owner
        if owner is None:
            return
        for b, e in self.owned.get(owner, ()):
            lo, hi = self.base + b, self.base + e
            walked = sorted(v for v in st.done if lo <= v < hi)
            ends = {}
            for v in walked:
                ins = self.decoded.get(v)
                if ins is not None:
                    ends[v] = v + ins.size
            starts = [lo] + [ends[v] for v in walked if v in ends]
            covered = set(walked)
            for g in starts:
                va = g
                while lo <= va < hi and va not in covered:
                    ins = self.decode(va)
                    if ins is None:
                        break
                    nxt = va + ins.size
                    if ins.kind == "call" and lo < nxt <= hi:
                        rva = nxt - self.base
                        if rva not in self.res.returns:
                            self.add_entry(nxt, "return-site")
                            callee = ins.imm - self.base if ins.imm is not None and self.base <= ins.imm < self.end else None
                            self.res.returns[rva] = (va - self.base, "sweep", callee, False)
                            if callee is not None:
                                self.res.edges.add((va - self.base, "sweep", callee))
                            self.res.faults["sweep return-site"] = self.res.faults.get("sweep return-site", 0) + 1
                    covered.add(va)
                    va = nxt


class _FuncState:
    def __init__(self, w: Walker, func: int):
        self.w, self.func = w, func
        self.owner = w.owner(func - w.base)
        self.done: set[int] = set()
        self.pending: list[tuple[int, object]] = []
        self.queued: set[int] = set()
        self.found: list[tuple[int, str]] = []
        self.bounds: dict[int, tuple] = {}     # in-range arm va -> (index reg, count, context)
        self.last_cmp = None
        self.switch_at = None
        self.consts: dict[int, int] = {}   # capstone register -> rip-relative address a lea put there (this path)
        self.last_load = None   # (va, table address, base value, signed, destination register): the last table load

    def queue(self, va: int, uc, ctx=None):
        if va in self.done or va in self.queued:
            return
        self.queued.add(va)
        self.pending.append((va, ctx if ctx is not None else uc.context_save()))

    def bounds_for_jmp(self, jmp_va: int):
        """The bounds check that guards this jmp: the nearest in-range arm before it."""
        best = None
        for arm, b in self.bounds.items():
            if arm <= jmp_va and jmp_va - arm < 0x80 and (best is None or arm > best[0]):
                best = (arm, b)
        return best


def build(pe: PE, seeds: list[int] | None = None, max_functions: int | None = None,
          max_insns: int = 200_000, log=sys.stderr, extra_seeds: list[int] | None = None,
          translator=None, check=()) -> Result:
    """Walk from `seeds` (VAs; default: every .pdata function, export, entry and address-taken
    pointer) until no new function turns up. Returns the block-entry map.

    translator (fexcheck.FexCheck): asked which decoded instructions it would not translate; those, and only
    those, are the extension sites behind .needs and .suspect. Without one, extensions are told by encoding
    (EVEX, XOP, opmask, TSX), which is what FEX lacks today but is a guess about it.

    check (rvas): judged for .suspect like the walk's own entries, without being walked."""
    w = Walker(pe, max_insns)
    if seeds is None:
        seeds = sorted({pe.base + r for r in pe.functions} | {pe.base + r for r in pe.exports}
                       | {pe.base + pe.entry} | {pe.base + r for r in pe.code_pointers()})
    # only code is walked: a DLL exports data too (msvcp's std::cout, in .data), and walking that as code makes
    # entries no translator will take (FEX: NoExec)
    seeds = [s for s in seeds if pe.is_code(s - pe.base)]
    extra_seeds = [s for s in (extra_seeds or []) if pe.is_code(s - pe.base)]
    queued = set(seeds)
    work = deque(sorted(seeds))
    # extra_seeds (VAs, e.g. entries a runtime was seen to enter): after the walk from the defaults, each one the
    # walk never reached is walked as a function of its own, so what it reaches gets an owner too
    later = deque(sorted(set(extra_seeds or [])))
    t0 = time.time()
    n = 0
    while True:
        if not work:
            while later and (later[0] in queued or later[0] - w.base in w.res.entries):
                later.popleft()
            if not later:
                break
            t = later.popleft(); queued.add(t); work.append(t)
        if max_functions is not None and n >= max_functions:
            break
        f = work.popleft()
        n += 1
        found = w.walk_function(f)
        w.st = None    # targets queued as functions are their own owners, not f's
        for t, how in found:
            if how == "lea" and t in w.tables:
                continue      # the address of a jump table in the code section, not of a function
            if t not in queued and w.base <= t < w.end and pe.is_code(t - w.base):
                queued.add(t)
                work.append(t)
                w.add_entry(t, how)
        if log and n % 5000 == 0:
            print(f"[gerald-x86] {n} functions, {len(w.res.entries)} entries, {len(work)} queued, "
                  f"{w.res.insns} insns, {time.time() - t0:.0f}s", file=log, flush=True)
    find_suspects(w, translator, check)
    # each extension site tags the block that holds it: the nearest entry at or below (a block ends at control
    # flow, and whatever follows control flow is an entry of its own)
    starts = sorted(w.res.entries)
    for site, ext in w.res.isa_sites.items():
        i = bisect.bisect_right(starts, site) - 1
        if i >= 0:
            w.res.needs[starts[i]] = ext
    return w.res


def find_suspects(w: "Walker", translator=None, check=()):
    """Fill w.res.suspect: every entry whose straight-line run (from the entry through its instructions until
    control flow or 256 instructions, through later entries it falls into) holds an overlapping instruction, a bad
    site, or an instruction needing an extension a translator lacks (AVX-512, XOP). Blocks the
    walk recorded but never ran (a return site after a call that doesn't return) are decoded here too. `check`: more
    rvas to judge the same way (entries a consumer lists that the walk didn't make: from play-throughs, older walks)."""
    base = w.base
    entries = set(w.res.entries) | {r for r in check if w.pe.is_code(r)}
    bad: dict[int, str] = dict(w.res.bad_sites)
    if translator is None:
        for r, ext in w.res.isa_sites.items():   # an extension a translator can't decode (AVX-512, XOP)
            bad.setdefault(r, ext.lower())
    blocks: dict[int, list[int]] = {}
    for e in entries:
        r, run = e, []
        for _ in range(256):
            va = r + base
            try:
                head = bytes(w.uc.mem_read(va, 2))
            except UcError:
                bad.setdefault(r, "undecodable"); run.append(r); break
            if head == b"\0\0":
                bad.setdefault(r, "zeros"); run.append(r); break     # FEX ends a non-entry block at two zero bytes
            ins = w.decode(va)
            run.append(r)
            if ins is None:
                bad.setdefault(r, "undecodable"); break
            if ins.mnem in _PRIVILEGED:
                bad.setdefault(r, f"privileged {ins.mnem}")
            if ins.isa and translator is None:
                bad.setdefault(r, ins.isa.lower())
            if ins.kind in ("jmp", "jcc", "stop"):
                break
            r += ins.size   # straight on, into the next entry's block too: falling through into bad code is bad
        blocks[e] = run
    # The definitive alignment: compiled code doesn't overlap itself, so a straight decode of each .pdata range
    # (a function or fragment, exact bounds from the unwind tables) gives its real instruction starts. An entry
    # inside a range but off that alignment came from a wrong branch target or data; it is flagged, never used to
    # stop the walk (a jump table embedded in a range can throw the straight decode off for a few bytes, and a real
    # entry flagged by mistake only costs a translation of its own)
    aligned = linear_starts(w.pe, w.res.functions)
    in_range = w.pe.function_of
    for e in entries:
        if e not in aligned:
            bad.setdefault(e, "misaligned")
    # jump tables inside a function's range (MSVC puts a switch's rva table after the code): an entry whose
    # aligned words just after it are rvas into the same function is in a table, whatever the decode says
    img, n = w.pe.image, len(w.pe.image)
    def rva_in(at, f):
        if at + 4 > n:
            return False
        v = struct.unpack_from("<I", img, at)[0]
        return in_range(v) == f and v != at
    for e in entries:
        f = in_range(e)
        if f is None:
            continue
        a4 = e & ~3
        if (rva_in(a4, f) and rva_in(a4 + 4, f)) or (rva_in(a4 + 4, f) and rva_in(a4 + 8, f)):
            bad.setdefault(e, "table")
    if translator is not None:
        # the translator's word replaces the encoding guess: every instruction decoded here (walked, or met in the
        # straight runs above) is asked about; those it rejects are the extension sites, labelled by encoding
        # where that names one
        dec_rvas = [va - base for va in w.decoded if w.base <= va < w.end]
        no = translator.rejected(dec_rvas)
        guess = dict(w.res.isa_sites)
        w.res.isa_sites.clear()
        for r, status in no.items():
            ins = w.decoded.get(r + base)
            label = (ins.isa if ins is not None and ins.isa else "") or guess.get(r) or f"FEX-{status}"
            w.res.isa_sites[r] = label
            bad.setdefault(r, label.lower())
        w.res.translator = str(translator)
    else:
        w.res.translator = "encoding"
    # side off the straight decode is wrong; elsewhere neither side can be told apart, so both are flagged
    dec = w.decoded
    for va, ins in list(dec.items()):
        if not (w.base <= va < w.end):
            continue
        for inner in range(va + 1, va + ins.size):
            if inner in dec:
                o, i = va - base, inner - base
                if in_range(o) is not None and (o in aligned) != (i in aligned):
                    wrong, right = (i, o) if o in aligned else (o, i)
                    bad.setdefault(wrong, f"overlap with {right:#x}")
                else:
                    bad.setdefault(o, f"overlap with {i:#x}")
                    bad.setdefault(i, f"overlap with {o:#x}")
    for e, run in blocks.items():
        for r in run:
            if r in bad:
                w.res.suspect[e] = (bad[r].split()[0], r)
                break


def linear_starts(pe, functions=()) -> set[int]:
    """The definitive alignment: instruction starts (rvas) of a straight decode of the executable sections, cut at
    every known function start (each .pdata range's begin, fragments included, and of `functions` - rvas the walk
    found - those outside .pdata ranges: leaf functions). Compiled code is laid out function after function and never overlaps
    itself, so each piece decodes on its real alignment; an undecodable byte is skipped (padding, an embedded table
    can throw a piece off for a few bytes)."""
    md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    out: set[int] = set()
    for sec in pe.sections:
        if not sec.executable:
            continue
        lo, hi = sec.rva, min(sec.rva + sec.size, len(pe.image))
        # a walked function start inside a .pdata range doesn't cut it: the unwind tables are the better word there,
        # and a wrong branch target the walk took for a function would otherwise look aligned
        cuts = sorted({lo} | {b for b, _, _ in pe.ranges if lo <= b < hi}
                      | {f for f in functions if lo <= f < hi and pe.function_of(f) is None})
        for b, e in zip(cuts, cuts[1:] + [hi]):
            pos = b
            while pos < e:
                last = pos
                for addr, size, _m, _o in md.disasm_lite(pe.image[pos:e], pos):
                    out.add(addr)
                    last = addr + size
                pos = last if last > pos else pos + 1
    return out
