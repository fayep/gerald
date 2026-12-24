"""gerald.x86: switch tables and instructions that fault on the walk's made-up data.

Regressions from The 7th Guest VR's exe (2026-12-24), each of which left code a translator needs without an entry:
- two switches through one table-base register loaded after the first bounds check (MSVC's `lea r11, [image base]`):
  the second enumerated against a stale base, found no case, and said nothing;
- a CPU exception (here a divide by zero) ended the path silently, so what followed was never walked;
- a switch bounded by `and idx, 2^k - 1` rather than cmp + ja was not enumerated.
"""
from __future__ import annotations

import struct

from gerald.x86 import walk
from gerald.x86.pe import PE, Section, IMAGE_SCN_MEM_EXECUTE

BASE = 0x140000000


def _pe(code: dict[int, bytes], functions: dict[int, int]) -> PE:
    size = 0x2000
    img = bytearray(size)
    for rva, b in code.items():
        img[rva:rva + len(b)] = b
    return PE(path="synthetic", base=BASE, size=size, entry=min(functions), timestamp=0,
              sections=[Section(".text", 0x1000, 0x1000, IMAGE_SCN_MEM_EXECUTE | 0x40000000)],
              image=bytes(img), functions=functions)


def _table(*rvas: int) -> bytes:
    return b"".join(struct.pack("<I", r) for r in rvas)


# mov eax, [r11 + rax*4 + disp32] ; add rax, r11 ; jmp rax
def _dispatch(table: int) -> bytes:
    return bytes([0x41, 0x8B, 0x84, 0x83]) + struct.pack("<I", table) + bytes([0x4C, 0x01, 0xD8, 0xFF, 0xE0])


def test_second_switch_through_the_same_base_register():
    code = {
        0x1000: bytes([0x83, 0xF9, 0x01,                     # cmp ecx, 1
                       0x77, 0x3B,                           # ja 0x1040 (default)
                       0x4C, 0x8D, 0x1D, 0xF4, 0xEF, 0xFF, 0xFF,  # 0x1005 lea r11, [rip - 0x100c] = image base
                       0x89, 0xC8])                          # 0x100c mov eax, ecx
                + _dispatch(0x1100),                         # 0x100e .. 0x101a jmp rax
        0x1020: bytes([0x83, 0xFA, 0x01,                     # case 0: cmp edx, 1
                       0x77, 0x1B,                           # ja 0x1040
                       0x89, 0xD0])                          # mov eax, edx
                + _dispatch(0x1108),                         # second switch, base still r11
        0x1038: bytes([0xC3]),                               # case 1
        0x1040: bytes([0xC3]),                               # default
        0x1050: bytes([0xC3]),                               # second switch, case 0
        0x1058: bytes([0xC3]),                               # second switch, case 1
        0x1100: _table(0x1020, 0x1038),
        0x1108: _table(0x1050, 0x1058),
    }
    r = walk.build(_pe(code, {0x1000: 0x1060}))
    assert r.entries.get(0x1020) == "switch-case" and r.entries.get(0x1038) == "switch-case"
    assert r.entries.get(0x1050) == "switch-case" and r.entries.get(0x1058) == "switch-case"
    assert not any("switch" in why for why in r.unresolved.values())


def test_path_continues_past_a_divide_by_zero():
    code = {0x1000: bytes([0x45, 0x31, 0xE4,                 # xor r12d, r12d
                           0xB8, 0x01, 0x00, 0x00, 0x00,     # mov eax, 1
                           0x31, 0xD2,                       # xor edx, edx
                           0x41, 0xF7, 0xF4,                 # 0x100a div r12d   (#DE)
                           0x85, 0xC9,                       # test ecx, ecx
                           0x74, 0x01,                       # 0x100f jz 0x1012
                           0x90,                             # 0x1011 nop
                           0xC3])}                           # 0x1012 ret
    r = walk.build(_pe(code, {0x1000: 0x1013}))
    assert r.entries.get(0x1011) == "fallthrough"
    assert 0x1012 in r.entries
    assert any("cpu exception" in k for k in r.faults)


def test_switch_bounded_by_a_mask():
    code = {
        0x1000: bytes([0x83, 0xE1, 0x01,                     # and ecx, 1
                       0x4C, 0x8D, 0x1D, 0xF6, 0xEF, 0xFF, 0xFF,  # 0x1003 lea r11, [rip - 0x100a] = image base
                       0x89, 0xC8])                          # 0x100a mov eax, ecx
                + _dispatch(0x1100),
        0x1020: bytes([0xC3]),
        0x1028: bytes([0xC3]),
        0x1100: _table(0x1020, 0x1028),
    }
    r = walk.build(_pe(code, {0x1000: 0x1030}))
    assert r.entries.get(0x1020) == "switch-case" and r.entries.get(0x1028) == "switch-case"
