"""Reject mid-body / desync openers that used to become junk F-entries."""
from __future__ import annotations

from gerald.roadmap import looks_like_function_entry
from rv_asm import MemUC, c_jr_ra


def _c_mv(rd_name: str, rs_name: str) -> bytes:
    """Encode c.mv rd, rs via Capstone round-trip from a known good pair.

    We build by patching a hand-checked encoding: c.mv is
    `1000 011 rd[4:0] rs2[4:0] 10` (CR-type, funct4=1000, op=10).
    """
    abi = {
        "zero": 0, "ra": 1, "sp": 2, "gp": 3, "tp": 4,
        "t0": 5, "t1": 6, "t2": 7,
        "s0": 8, "s1": 9,
        "a0": 10, "a1": 11, "a2": 12, "a3": 13, "a4": 14, "a5": 15,
        "a6": 16, "a7": 17,
    }
    rd, rs = abi[rd_name], abi[rs_name]
    # c.mv: funct4=0b1000, rd, rs2, op=0b10  →  1000 011 ..... ..... 10 when
    # using the c.mv alias of c.add with rs1=rd (RVC spec). Encoding:
    # bits [15:13]=100, [12]=0? Actually c.mv is Quadrant 2:
    # 1000 | rd[4:0] | rs2[4:0] | 10  with funct4 high nibble 1000 for c.mv
    # Capstone expects: 0x8002 | (rd<<7) | (rs<<2)  for the common form?
    word = 0x8002 | ((rd & 0x1F) << 7) | ((rs & 0x1F) << 2)
    data = word.to_bytes(2, "little")
    from capstone import Cs, CS_ARCH_RISCV, CS_MODE_RISCV32, CS_MODE_RISCVC
    md = Cs(CS_ARCH_RISCV, CS_MODE_RISCV32 | CS_MODE_RISCVC)
    insn = list(md.disasm(data, 0x1000))[0]
    assert insn.mnemonic == "c.mv", (insn.mnemonic, insn.op_str, data.hex())
    assert insn.op_str.replace(" ", "") == f"{rd_name},{rs_name}"
    return data


def test_mv_from_a0_accepted_as_entry():
    # Leaf shuffle: c.mv a3, a0 ; c.jr ra  (pad — entry check reads 8 bytes)
    blob = _c_mv("a3", "a0") + c_jr_ra() + b"\x00\x00\x00\x00"
    assert looks_like_function_entry(MemUC(0x42001000, blob), 0x42001000)


def test_mv_from_tp_rejected_as_entry():
    # F889-shaped desync opener
    blob = _c_mv("a1", "tp") + c_jr_ra() + b"\x00\x00\x00\x00"
    assert not looks_like_function_entry(MemUC(0x42001000, blob), 0x42001000)


def test_mv_from_sp_rejected_as_entry():
    blob = _c_mv("a4", "sp") + c_jr_ra() + b"\x00\x00\x00\x00"
    assert not looks_like_function_entry(MemUC(0x42001000, blob), 0x42001000)
