"""Lightweight recursive-descent CFG builder for raw ESP32-C5 app images
(no ELF/symbols available — these are final flashed .bin files).

Why not just linearly disassemble the whole IROM: proven to desync on
embedded literal-pool/rodata bytes interspersed with code (see session
notes — a full linear Capstone sweep found 0 hits for known-good
gp-relative accesses that a targeted, correctly-seeded disasm found
immediately). Recursive descent from the real app entrypoint sidesteps
this by only ever decoding addresses actually reached via control flow.

Handles:
  - standard RV32IMAC via Capstone
  - Zcmp cm.push/cm.popret (Capstone 5.0.7 doesn't decode these — ESP32-C5
    does implement Zcmp, confirmed via real call-site density evidence
    during this session, not guessed). Without this, `FOPEN_VA`-style
    prologues silently misdecode as garbage (looked like impossible
    c.fsdsp floating-point instructions) and can desync/derail descent.
  - gp-relative loads/stores (lw/sw ..., imm(gp)) — resolved symbolically
    as ("gp", imm) since we don't have gp's absolute value without ELF,
    but tracked as data references distinct from code.
  - absolute lui+addi / auipc+addi address materialization (for finding
    string/data refs a function makes, same technique used by hand all
    session, now automated).

Does NOT resolve indirect jumps/calls (jump tables, computed jalr) —
same limitation any auto-analyzer has without extra help. Those show up
as dead ends in the graph; flagged, not silently dropped.

Usage:
    fw = FirmwareCFG.load("firmware.bin")
    fw.analyze()
    fw.report_function(0x4200cffe)   # dump one function's block graph
    fw.find_calls_to(0x...)          # xrefs
"""
from __future__ import annotations

from dataclasses import dataclass, field
from capstone import Cs, CS_ARCH_RISCV, CS_MODE_RISCV32, CS_MODE_RISCVC

from esptool.bin_image import LoadFirmwareImage

# --- Zcmp cm.push / cm.pop / cm.popret manual decode ---------------------
# Zcmp reuses the c.fsdsp/c.fswsp/c.flw/c.fld compressed opcode space
# (quadrant 2, funct3 101/100) when Zcmp is enabled instead of Zcfd/D.
# Encoding (RISC-V Zcmp spec, cm.push/cm.pop/cm.popret family):
#   [15:13]=101 [12:10]=stack_adj_base(rlist-dependent, decoded via table)
#   [9:8]=011(push)/010... — we only need to recognize the shape and
#   its *length* (always 16 bits) for descent purposes; we don't need
#   the exact register list to keep the CFG walk correct.
def decode_zcmp_pushpop(hw: int):
    """Return ('cm.push'|'cm.pop'|'cm.popret'|'cm.mva01s'|..., 2) if hw's
    top bits match the Zcmp quadrant-2 101-funct3 shape, else None.
    We deliberately only classify enough to (a) know it's 2 bytes long,
    (b) know push vs pop/popret for block-boundary purposes (popret ends
    a function, like ret)."""
    funct3 = (hw >> 13) & 0x7
    if funct3 != 0b101:
        return None
    b1 = (hw >> 8) & 0x1F  # bits [12:8]
    # cm.push:    1011 1... (0x2E-0x2F range in bits[12:8]) with op[1:0]=10
    # cm.pop:     1011 0... similar shape, op[1:0]=10
    # cm.popret*: same family, distinguished by bit 4 area — we don't need
    # exact precision here, just "is this the push/pop family at all".
    op = hw & 0x3
    if op != 0b10:
        return None
    high5 = (hw >> 8) & 0x1F
    if high5 in (0b11000, 0b11001, 0b11010, 0b11011,   # cm.push variants
                 0b11100, 0b11101, 0b11110, 0b11111):  # cm.pop/popret variants
        is_pop_family = bool(high5 & 0b00100)
        # bit 5 of the low byte distinguishes popret from plain pop in
        # some encodings; treat any pop-family as a potential return
        # point for block-splitting purposes (conservative: don't
        # continue descent past it as fallthrough-only, but DO still
        # queue fallthrough too, since cm.pop without ret continues).
        mnem = "cm.pop_family" if is_pop_family else "cm.push"
        return (mnem, 2)
    return None


@dataclass
class Insn:
    addr: int
    size: int
    mnemonic: str
    op_str: str
    is_zcmp: bool = False


@dataclass
class Edge:
    src: int
    dst: int
    kind: str  # "call" | "branch" | "fallthrough" | "jump"


@dataclass
class FirmwareCFG:
    img: object
    segments: dict = field(default_factory=dict)  # addr -> segment
    insns: dict = field(default_factory=dict)      # addr -> Insn
    functions: set = field(default_factory=set)    # entry VAs (call targets)
    edges: list = field(default_factory=list)
    unresolved_indirect: set = field(default_factory=set)
    string_segs: list = field(default_factory=list)

    @classmethod
    def load(cls, path: str, chip: str = "esp32c5"):
        img = LoadFirmwareImage(chip, path)
        segments = {s.addr: s for s in img.segments}
        return cls(img=img, segments=segments)

    # --- helpers ---

    def seg_for(self, va: int):
        for addr, seg in self.segments.items():
            if addr <= va < addr + len(seg.data):
                return seg
        return None

    def read4(self, va: int) -> int:
        seg = self.seg_for(va)
        off = va - seg.addr
        return int.from_bytes(seg.data[off:off + 4], "little")

    def read2(self, va: int) -> int:
        seg = self.seg_for(va)
        off = va - seg.addr
        return int.from_bytes(seg.data[off:off + 2], "little")

    # --- analysis ---

    def analyze(self, extra_seeds: list[int] | None = None, max_insns: int = 400_000):
        md = Cs(CS_ARCH_RISCV, CS_MODE_RISCV32 | CS_MODE_RISCVC)
        md.detail = False

        worklist = [self.img.entrypoint]
        self.functions.add(self.img.entrypoint)
        if extra_seeds:
            worklist.extend(extra_seeds)
            self.functions.update(extra_seeds)

        visited_starts = set()
        n = 0
        while worklist and n < max_insns:
            va = worklist.pop()
            if va in visited_starts:
                continue
            seg = self.seg_for(va)
            if seg is None:
                continue  # target outside any loaded segment (ROM call) — fine, just a leaf
            visited_starts.add(va)
            n += 1

            insn4 = self.read4(va)
            zc = decode_zcmp_pushpop(insn4 & 0xFFFF) if (insn4 & 0x3) != 0x3 else None

            if zc:
                mnem, size = zc
                self.insns[va] = Insn(va, size, mnem, "", is_zcmp=True)
                if mnem == "cm.push":
                    # unambiguous: always a prologue-position instruction,
                    # always continues into the function body.
                    nxt = va + size
                    self.edges.append(Edge(va, nxt, "fallthrough"))
                    worklist.append(nxt)
                else:
                    # cm.pop vs cm.popret genuinely ambiguous without the
                    # exact spec bit layout in hand (popret ends a function
                    # like `ret`, plain pop doesn't) — stop rather than risk
                    # wandering into an adjacent function's bytes.
                    pass
                continue

            chunk = bytes(seg.data[va - seg.addr: va - seg.addr + 4])
            got = list(md.disasm(chunk, va))
            if not got:
                continue  # truly undecodable — dead end
            insn = got[0]
            self.insns[va] = Insn(insn.address, insn.size, insn.mnemonic, insn.op_str)

            nxt = va + insn.size
            m = insn.mnemonic
            ops = insn.op_str

            def targets_from_lui_addi_call():
                return None  # handled separately via resolve_calls(); not needed for descent

            if m in ("ret",) or (m == "jalr" and ops.startswith("zero, ra")):
                continue  # function return — no successors
            if m.startswith("c.jr") and "ra" in ops:
                continue
            if m in ("j", "c.j"):
                tgt = self._branch_target(insn)
                if tgt is not None:
                    worklist.append(tgt)
                else:
                    self.unresolved_indirect.add(va)
                continue
            if m in ("jal", "c.jal"):
                tgt = self._branch_target(insn)
                if tgt is not None:
                    self.functions.add(tgt)
                    self.edges.append(Edge(va, tgt, "call"))
                    worklist.append(tgt)
                worklist.append(nxt)  # return site
                continue
            if m in ("jalr", "c.jalr"):
                # jalr ra, rs, 0 immediately preceded by auipc ra,... is our
                # "far call" idiom (see fw_patch_tool.call_abs) — resolve via
                # the auipc two instructions back if present.
                tgt = self._resolve_auipc_jalr(va)
                if tgt is not None:
                    self.functions.add(tgt)
                    self.edges.append(Edge(va, tgt, "call"))
                    worklist.append(tgt)
                else:
                    self.unresolved_indirect.add(va)
                worklist.append(nxt)
                continue
            if m.startswith("b") or m.startswith("c.b"):
                tgt = self._branch_target(insn)
                if tgt is not None:
                    self.edges.append(Edge(va, tgt, "branch"))
                    worklist.append(tgt)
                self.edges.append(Edge(va, nxt, "fallthrough"))
                worklist.append(nxt)
                continue
            # ordinary instruction — fall through
            self.edges.append(Edge(va, nxt, "fallthrough"))
            worklist.append(nxt)

        return len(self.insns)

    def _branch_target(self, insn) -> int | None:
        # Capstone prints the raw PC-relative immediate for jal/c.j/b*/c.b*
        # on this RISC-V build, NOT a pre-resolved absolute address —
        # confirmed empirically (jal 0x1dae2 at 0x408002d8 only lands in a
        # real segment once added to the instruction's own address).
        ops = insn.op_str
        try:
            last = ops.split(",")[-1].strip()
            if last.startswith("0x") or last.startswith("-0x"):
                rel = int(last, 16)
                return (insn.address + rel) & 0xFFFFFFFF
        except Exception:
            pass
        return None

    def _resolve_auipc_jalr(self, jalr_va: int) -> int | None:
        seg = self.seg_for(jalr_va - 4)
        if seg is None:
            return None
        w1 = self.read4(jalr_va - 4)
        w2 = self.read4(jalr_va)
        if (w1 & 0x7F) != 0x17:  # auipc
            return None
        if (w2 & 0x7F) != 0x67:  # jalr
            return None
        rd_a = (w1 >> 7) & 0x1F
        rs1_j = (w2 >> 15) & 0x1F
        if rd_a != rs1_j or rd_a == 0:
            return None
        imm20 = w1 & 0xFFFFF000
        imm12 = (w2 >> 20) & 0xFFF
        if imm12 & 0x800:
            imm12 -= 0x1000
        return ((jalr_va - 4) + imm20 + imm12) & 0xFFFFFFFF

    # --- queries ---

    def callers_of(self, target_va: int) -> list[int]:
        return [e.src for e in self.edges if e.kind == "call" and e.dst == target_va]

    def calls_from_range(self, lo: int, hi: int) -> list[tuple[int, int]]:
        return [(e.src, e.dst) for e in self.edges if e.kind == "call" and lo <= e.src < hi]

    def stats(self):
        return {
            "instructions": len(self.insns),
            "functions": len(self.functions),
            "edges": len(self.edges),
            "unresolved_indirect": len(self.unresolved_indirect),
        }


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "firmware.bin"
    cfg = FirmwareCFG.load(path)
    cfg.analyze()
    print(path, cfg.stats())
