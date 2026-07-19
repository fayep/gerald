"""Tiny RV32/RVC encoders for synthetic control-flow tests.

Encodings are checked against Capstone at build time so a bad immediate
or funct3 fails the test suite instead of silently testing the wrong insn.
"""
from __future__ import annotations

import struct

import capstone

_MD = capstone.Cs(capstone.CS_ARCH_RISCV, capstone.CS_MODE_RISCV32 | capstone.CS_MODE_RISCVC)


def _disasm_one(data: bytes, addr: int = 0x1000):
    insns = list(_MD.disasm(data, addr))
    assert insns, f"Capstone rejected {data.hex()}"
    return insns[0]


def encode_branch(imm: int, rs1: int, rs2: int, funct3: int) -> bytes:
    """RV32 B-type. `imm` is a byte offset from the branch PC (even)."""
    if imm % 2:
        raise ValueError("branch imm must be even")
    i = imm
    word = (
        (((i >> 12) & 1) << 31)
        | (((i >> 5) & 0x3F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 7) << 12)
        | (((i >> 1) & 0xF) << 8)
        | (((i >> 11) & 1) << 7)
        | 0x63
    )
    return struct.pack("<I", word & 0xFFFFFFFF)


def encode_jal(imm: int, rd: int) -> bytes:
    if imm % 2:
        raise ValueError("jal imm must be even")
    i = imm
    word = (
        (((i >> 20) & 1) << 31)
        | (((i >> 1) & 0x3FF) << 21)
        | (((i >> 11) & 1) << 20)
        | (((i >> 12) & 0xFF) << 12)
        | ((rd & 0x1F) << 7)
        | 0x6F
    )
    return struct.pack("<I", word & 0xFFFFFFFF)


def beqz(rs1: int, imm: int) -> bytes:
    data = encode_branch(imm, rs1, 0, 0)
    insn = _disasm_one(data)
    assert insn.mnemonic in ("beq", "beqz"), insn.mnemonic
    return data


def bnez(rs1: int, imm: int) -> bytes:
    data = encode_branch(imm, rs1, 0, 1)
    insn = _disasm_one(data)
    assert insn.mnemonic in ("bne", "bnez"), insn.mnemonic
    return data


def j(imm: int) -> bytes:
    """Unconditional jump via `jal x0, imm` (Capstone often prints `j`)."""
    data = encode_jal(imm, 0)
    insn = _disasm_one(data)
    assert insn.mnemonic in ("jal", "j"), insn.mnemonic
    assert insn.mnemonic != "jal" or _rd(data) == 0
    return data


def jal_ra(imm: int) -> bytes:
    data = encode_jal(imm, 1)
    insn = _disasm_one(data)
    assert insn.mnemonic == "jal", insn.mnemonic
    return data


def c_jr_ra() -> bytes:
    data = b"\x82\x80"  # c.jr ra
    assert _disasm_one(data).mnemonic in ("c.jr", "jr")
    return data


def c_li(rd: int, imm: int) -> bytes:
    """Find a c.li encoding Capstone accepts for rd/imm (small search)."""
    # c.li is CI-type; brute the 16-bit space for a matching disasm.
    for word in range(0x10000):
        data = struct.pack("<H", word)
        insns = list(_MD.disasm(data, 0x1000))
        if not insns or insns[0].size != 2:
            continue
        if insns[0].mnemonic not in ("c.li", "c.mv"):
            continue
        # c.li rd, imm
        parts = [p.strip() for p in insns[0].op_str.split(",")]
        if len(parts) != 2:
            continue
        reg, val = parts
        if reg in (f"x{rd}", _abi(rd)) and int(val, 0) == imm:
            return data
    raise AssertionError(f"no c.li x{rd}, {imm} encoding found")


def c_beqz(rs1p: int, imm: int) -> bytes:
    """Compressed beqz; rs1p is the compressed register number (8+rs1p)."""
    for word in range(0x10000):
        data = struct.pack("<H", word)
        insns = list(_MD.disasm(data, 0x1000))
        if not insns or insns[0].mnemonic != "c.beqz":
            continue
        # op_str like "a0, 0x10" or "s0, -4"
        parts = [p.strip() for p in insns[0].op_str.split(",")]
        if len(parts) != 2:
            continue
        reg, off = parts
        want = _abi(8 + rs1p)
        if reg in (want, f"x{8 + rs1p}") and int(off, 0) == imm:
            return data
    raise AssertionError(f"no c.beqz {_abi(8 + rs1p)}, {imm:#x} encoding")


def c_j(imm: int) -> bytes:
    for word in range(0x10000):
        data = struct.pack("<H", word)
        insns = list(_MD.disasm(data, 0x1000))
        if not insns or insns[0].mnemonic != "c.j":
            continue
        if int(insns[0].op_str.strip(), 0) == imm:
            return data
    raise AssertionError(f"no c.j {imm:#x} encoding")


def _rd(data: bytes) -> int:
    return (int.from_bytes(data[:4], "little") >> 7) & 0x1F


def _abi(n: int) -> str:
    names = {
        0: "zero", 1: "ra", 2: "sp", 3: "gp", 4: "tp",
        5: "t0", 6: "t1", 7: "t2", 8: "s0", 9: "s1",
        10: "a0", 11: "a1", 12: "a2", 13: "a3", 14: "a4", 15: "a5",
        16: "a6", 17: "a7",
    }
    return names.get(n, f"x{n}")


class MemUC:
    """Minimal stand-in for Unicorn uc with mem_read for classify()."""

    def __init__(self, base: int, blob: bytes):
        self.base = base
        self.blob = bytearray(blob)

    def mem_read(self, addr: int, size: int) -> bytes:
        off = addr - self.base
        if off < 0 or off + size > len(self.blob):
            raise ValueError(f"out of range read {hex(addr)}")
        return bytes(self.blob[off: off + size])
