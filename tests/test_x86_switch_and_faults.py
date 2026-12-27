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


def _selfrel(base: int, *targets: int) -> bytes:
    return b"".join(struct.pack("<i", t - base) for t in targets)


def test_clang_switch_with_work_between_the_check_and_the_jmp():
    # the 7th Guest's ISPC code at exe+0x2b8be8: and eax, 63 ; cmp eax, 16 ; mov [rsp+x], r10 ; ja default ;
    # AVX work Unicorn lacks ; lea rdx, [table] ; movsxd rax, [rdx+rax*4] ; add rax, rdx ; jmp rax
    code = {
        0x1000: bytes([0x89, 0xC8,                                  # mov eax, ecx
                       0x83, 0xE0, 0x3F,                            # and eax, 63
                       0x83, 0xF8, 0x01,                            # cmp eax, 1
                       0x4C, 0x89, 0x94, 0x24, 0x00, 0x02, 0x00, 0x00,  # mov [rsp+0x200], r10
                       0x77, 0x2E,                                  # 0x1010 ja 0x1040 (default)
                       0xC4, 0xE3, 0x7D, 0x19, 0xCA, 0x01,          # 0x1012 vextractf128 xmm2, ymm1, 1
                       0x48, 0x8D, 0x15, 0xE1, 0x00, 0x00, 0x00,    # 0x1018 lea rdx, [rip + 0xe1] = 0x1100
                       0x48, 0x63, 0x04, 0x82,                      # 0x101f movsxd rax, [rdx + rax*4]
                       0x48, 0x01, 0xD0,                            # 0x1023 add rax, rdx
                       0xFF, 0xE0]),                                # 0x1026 jmp rax
        0x1030: bytes([0xC3]),
        0x1038: bytes([0xC3]),
        0x1040: bytes([0xC3]),
        0x1100: _selfrel(0x1100, 0x1030, 0x1038) + _selfrel(0x1100, 0x1F00, 0x1F10),   # a neighbour's table after
    }
    r = walk.build(_pe(code, {0x1000: 0x1050}))
    assert r.entries.get(0x1030) == "switch-case" and r.entries.get(0x1038) == "switch-case"
    assert r.switches[0x1026] == 2          # the cmp's bound (2), not the mask's (64)


def test_blocks_needing_avx512_or_xop_are_tagged():
    code = {0x1000: bytes([0x85, 0xC9,                                    # test ecx, ecx
                           0x74, 0x0A,                                    # jz 0x100e
                           0x62, 0xF1, 0x7C, 0x48, 0x28, 0xC1,            # 0x1004 vmovaps zmm0, zmm1 (EVEX)
                           0xEB, 0x0A,                                    # jmp 0x1016
                           0x90, 0x90,
                           0x8F, 0xE8, 0x78, 0xC2, 0xC1, 0x08,            # 0x100e vprotd xmm0, xmm1, 8 (XOP)
                           0xEB, 0x00,                                    # jmp 0x1016
                           0xC3])}                                        # 0x1016 ret
    r = walk.build(_pe(code, {0x1000: 0x1017}))
    assert r.needs.get(0x1004) == "AVX-512"
    assert r.needs.get(0x100E) == "XOP"
    assert 0x1000 not in r.needs and 0x1016 not in r.needs
    assert walk._extension(bytes([0x8F, 0xC0])) == ""                     # pop rax: not XOP


def test_image_base_kept_in_a_volatile_register_across_a_call():
    # exe+0x4cc10ac: lea r9, [image base] ; call f ; ... switch through r9 (MSVC keeps it: f leaves r9 alone)
    code = {
        0x1000: bytes([0x4C, 0x8D, 0x0D, 0xF9, 0xEF, 0xFF, 0xFF,  # lea r9, [rip - 0x1007] = image base
                       0xE8, 0x44, 0x00, 0x00, 0x00,              # 0x1007 call 0x1050
                       0x89, 0xC8,                                # 0x100c mov eax, ecx
                       0x83, 0xF8, 0x01,                          # cmp eax, 1
                       0x77, 0x2B,                                # 0x1011 ja 0x103e
                       0x41, 0x8B, 0x84, 0x81, 0x00, 0x11, 0x00, 0x00,  # mov eax, [r9 + rax*4 + 0x1100]
                       0x4C, 0x01, 0xC8,                          # add rax, r9
                       0xFF, 0xE0]),                              # 0x101e jmp rax
        0x1030: bytes([0xC3]),
        0x1038: bytes([0xC3]),
        0x103E: bytes([0xC3]),
        0x1050: bytes([0xC3]),                                    # f: leaves r9 alone
        0x1100: _table(0x1030, 0x1038),
    }
    r = walk.build(_pe(code, {0x1000: 0x1040, 0x1050: 0x1051}))
    assert r.entries.get(0x1030) == "switch-case" and r.entries.get(0x1038) == "switch-case"


def test_virtual_tail_call_after_a_compare_is_not_a_switch():
    code = {0x1000: bytes([0x83, 0xFA, 0x01,                      # cmp edx, 1
                           0x77, 0x06,                            # ja 0x100b
                           0x48, 0x8B, 0x01,                      # mov rax, [rcx]
                           0xFF, 0x60, 0x20,                      # jmp [rax + 0x20]  (virtual tail call)
                           0xC3])}
    r = walk.build(_pe(code, {0x1000: 0x100C}))
    assert 0x1008 not in r.switches
    assert "switch" not in r.unresolved.get(0x1008, "")


def test_path_continues_past_a_rep_string_op():
    code = {0x1000: bytes([0xB9, 0x10, 0x00, 0x00, 0x00,     # mov ecx, 16
                           0x48, 0x8D, 0x7C, 0x24, 0x08,     # lea rdi, [rsp + 8]
                           0xF3, 0xAB,                       # 0x100a rep stosd
                           0x85, 0xD2,                       # test edx, edx
                           0x74, 0x01,                       # 0x100e jz 0x1011
                           0x90,                             # 0x1010 nop
                           0xC3])}                           # 0x1011 ret
    r = walk.build(_pe(code, {0x1000: 0x1012}))
    assert r.entries.get(0x1010) == "fallthrough" and 0x1011 in r.entries


def test_switch_indexed_by_a_copy_made_before_the_bounds_check():
    # exe+0x429a590: mov r13d, edx ; cmp edx, N ; ja default ; ... table indexed by r13: varying edx changes nothing,
    # so the cases come from reading the table the walk saw loaded
    code = {
        0x1000: bytes([0x41, 0x89, 0xD5,                          # mov r13d, edx
                       0x83, 0xFA, 0x02,                          # cmp edx, 2
                       0x77, 0x3B,                                # 0x1006 ja 0x1043
                       0x4C, 0x8D, 0x1D, 0xF1, 0xEF, 0xFF, 0xFF,  # 0x1008 lea r11, [rip - 0x100f] = image base
                       0x43, 0x8B, 0x84, 0xAB, 0x00, 0x11, 0x00, 0x00,  # 0x100f mov eax, [r11 + r13*4 + 0x1100]
                       0x4C, 0x01, 0xD8,                          # 0x1017 add rax, r11
                       0xFF, 0xE0]),                              # 0x101a jmp rax
        0x1030: bytes([0xC3]), 0x1038: bytes([0xC3]), 0x1040: bytes([0xC3]), 0x1043: bytes([0xC3]),
        0x1100: _table(0x1030, 0x1038, 0x1040),
    }
    r = walk.build(_pe(code, {0x1000: 0x1050}))
    assert all(r.entries.get(t) == "switch-case" for t in (0x1030, 0x1038, 0x1040))
    assert r.switches[0x101A] == 3


def test_unbounded_table_jump_is_read_from_its_table():
    # exe+0x24bd0a3: mov eax, [rdx + 4] ; dec eax ; ... mov eax, [r11 + rcx*4 + table] ; add rax, r11 ; jmp rax
    code = {
        0x1000: bytes([0x8B, 0x42, 0x04,                          # mov eax, [rdx + 4]  (made-up: 0)
                       0xFF, 0xC8,                                # dec eax
                       0x48, 0x63, 0xC8,                          # movsxd rcx, eax
                       0x4C, 0x8D, 0x1D, 0xF1, 0xEF, 0xFF, 0xFF,  # 0x1008 lea r11, [rip - 0x100f] = image base
                       0x41, 0x8B, 0x84, 0x8B, 0x00, 0x11, 0x00, 0x00,  # 0x100f mov eax, [r11 + rcx*4 + 0x1100]
                       0x4C, 0x01, 0xD8,                          # add rax, r11
                       0xFF, 0xE0]),                              # 0x101a jmp rax
        0x1030: bytes([0xC3]), 0x1038: bytes([0xC3]),
        0x1100: _table(0x1030, 0x1038),
    }
    r = walk.build(_pe(code, {0x1000: 0x1040}))
    assert r.entries.get(0x1030) == "switch-case" and r.entries.get(0x1038) == "switch-case"


def _unbounded_selfrel(rva: int, table: int) -> bytes:
    # movsxd rcx, [rdx + 4] ; lea rax, [table] ; movsxd rcx, [rax + rcx*4] ; add rcx, rax ; jmp rcx   (made-up index: 0)
    return bytes([0x48, 0x63, 0x4A, 0x04, 0x48, 0x8D, 0x05]) + struct.pack("<i", table - (rva + 11)) \
        + bytes([0x48, 0x63, 0x0C, 0x88, 0x48, 0x01, 0xC1, 0xFF, 0xE1])


def test_self_relative_table_ends_where_the_next_begins():
    # Wanderer's ISPC code (exe+0x2bc726): no .pdata, no bounds check, tables back to back in .text. The second one's
    # entries read against the first one's base are 8 bytes short of its cases
    first, second = 0x1100, 0x1108
    code = {
        0x1000: _unbounded_selfrel(0x1000, first),
        0x1020: _unbounded_selfrel(0x1020, second),            # first table, case 0: a second switch
        0x1038: bytes([0xC3]),                                    # first table, case 1
        0x1050: bytes([0xC3]), 0x1060: bytes([0xC3]),             # second table's cases
        first: _selfrel(first, 0x1020, 0x1038),
        second: _selfrel(second, 0x1050, 0x1060),
        0x1110: struct.pack("<i", 0x7FFFFFF),
    }
    pe = _pe(code, {0x1F00: 0x1F01})                              # an unrelated function: 0x1000 has no .pdata
    r = walk.build(pe, seeds=[BASE + 0x1000])
    cases = {a for a, k in r.kinds.items() if "switch-case" in k}
    assert cases == {0x1020, 0x1038, 0x1050, 0x1060}
    assert first not in r.functions and second not in r.functions  # a lea to a table isn't a function's address


def test_bound_of_a_byte_mapped_switch_is_not_the_table_size():
    # MSVC: cmp ecx, 3 ; ja ; lea r11, [image base] ; movzx eax, byte [r11 + rcx + bytes] ; mov eax, [r11 + rax*4 + table] ;
    # add rax, r11 ; jmp rax   (4 indices, 2 slots, then bytes that also read as an address in the function)
    code = {
        0x1000: bytes([0x83, 0xF9, 0x03,                          # cmp ecx, 3
                       0x77, 0x3B,                                # 0x1003 ja 0x1040
                       0x4C, 0x8D, 0x1D, 0xF4, 0xEF, 0xFF, 0xFF,  # 0x1005 lea r11, [rip - 0x100c] = image base
                       0x41, 0x0F, 0xB6, 0x84, 0x0B, 0x0C, 0x11, 0x00, 0x00])  # movzx eax, byte [r11 + rcx + 0x110c]
                + _dispatch(0x1100),
        0x1030: bytes([0xC3]), 0x1038: bytes([0xC3]), 0x1040: bytes([0xC3]),
        0x1100: _table(0x1030, 0x1038, 0x1035),
        0x110C: bytes([0, 1, 1, 0]),
    }
    r = walk.build(_pe(code, {0x1000: 0x1050}))
    assert {a for a, k in r.kinds.items() if "switch-case" in k} == {0x1030, 0x1038}


def test_walk_started_inside_a_function_keeps_its_branches():
    code = {
        0x1000: bytes([0x90, 0x90, 0x90, 0x90,
                       0x85, 0xC9,                                # 0x1004 test ecx, ecx
                       0x74, 0x02,                                # jz 0x100a
                       0xEB, 0x02,                                # 0x1008 jmp 0x100c
                       0x90, 0x90,
                       0xC3]),                                    # 0x100c ret
    }
    r = walk.build(_pe(code, {0x1000: 0x100D}), seeds=[BASE + 0x1004])
    assert r.functions == {0x1004}
    assert not any(k & {"tail", "cond-tail"} for k in r.kinds.values())
    assert 0x100A in r.entries and 0x100C in r.entries


def test_function_read_as_data_is_still_a_function():
    # The 7th Guest's leaf function at exe+0x133cc20 (no .pdata): a pointer to it was left where made-up data led a
    # dword load, which doesn't make it a jump table
    code = {
        0x1000: bytes([0x48, 0x8D, 0x05, 0x39, 0x00, 0x00, 0x00,  # lea rax, [rip + 0x39] = 0x1040
                       0x8B, 0x14, 0x88,                          # mov edx, [rax + rcx*4]
                       0xC3]),
        0x1040: bytes([0x8B, 0x02, 0xC3]),                        # mov eax, [rdx] ; ret
    }
    r = walk.build(_pe(code, {0x1000: 0x100B}))
    assert 0x1040 in r.functions


def test_bounded_table_is_read_to_its_count_past_a_stray_lea_target(monkeypatch):
    # A bounds check gives the count. Where no index runs to the jmp (AVX Unicorn lacks), the table is all there is,
    # so the scan itself is checked: a rip-relative lea elsewhere that points at the table's second slot (or bytes
    # inside another instruction that read as one) must not end it there. Only a table without a count ends at the
    # next lea's target.
    code = {
        0x1000: bytes([0x89, 0xC8,                                  # mov eax, ecx
                       0x83, 0xE0, 0x3F,                            # and eax, 63
                       0x83, 0xF8, 0x01,                            # cmp eax, 1
                       0x4C, 0x89, 0x94, 0x24, 0x00, 0x02, 0x00, 0x00,  # mov [rsp+0x200], r10
                       0x77, 0x2E,                                  # 0x1010 ja 0x1040 (default)
                       0xC4, 0xE3, 0x7D, 0x19, 0xCA, 0x01,          # 0x1012 vextractf128 xmm2, ymm1, 1
                       0x48, 0x8D, 0x15, 0xE1, 0x00, 0x00, 0x00,    # 0x1018 lea rdx, [rip + 0xe1] = 0x1100
                       0x48, 0x63, 0x04, 0x82,                      # 0x101f movsxd rax, [rdx + rax*4]
                       0x48, 0x01, 0xD0,                            # 0x1023 add rax, rdx
                       0xFF, 0xE0]),                                # 0x1026 jmp rax
        0x1030: bytes([0xC3]),
        0x1038: bytes([0xC3]),
        0x1040: bytes([0xC3]),
        0x1100: _selfrel(0x1100, 0x1030, 0x1038),
        0x1200: bytes([0x48, 0x8D, 0x05]) + struct.pack("<i", 0x1104 - 0x1207) + bytes([0xC3]),   # lea rax, [0x1104]
    }
    scans = []
    scan = walk.Walker._scan_table
    monkeypatch.setattr(walk.Walker, "_scan_table",
                        lambda self, st, jmp, ins, n: scans.append((n, scan(self, st, jmp, ins, n))) or scans[-1][1])
    r = walk.build(_pe(code, {0x1000: 0x1050, 0x1200: 0x1208}))
    assert r.entries.get(0x1030) == "switch-case" and r.entries.get(0x1038) == "switch-case"
    assert scans == [(2, [BASE + 0x1030, BASE + 0x1038])]
