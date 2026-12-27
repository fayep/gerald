"""gerald.x86: every code reference becomes an edge (site, kind, target). Regression for the 7th Guest cut: a
function reached only by a tail jump (exe+0xac9ac0, from two `jmp rel32` thunks) had no recorded referrer, because
.returns keeps calls only, so a reachability pass from what ran dropped it.
"""
from __future__ import annotations

from gerald.x86 import walk
from gerald.x86.pe import PE, Section, IMAGE_SCN_MEM_EXECUTE

BASE = 0x140000000

# f1 @0x1000: lea rcx,[rip+x] -> f3 ; call f2 ; jmp f4          f2 @0x1020: ret   f3 @0x1030: ret   f4 @0x1040: ret
CODE = {
    0x1000: bytes([0x48, 0x8D, 0x0D, 0x29, 0x00, 0x00, 0x00,   # 0x1000 lea rcx, [rip+0x29] -> 0x1030
                   0xE8, 0x14, 0x00, 0x00, 0x00,               # 0x1007 call 0x1020
                   0xE9, 0x2F, 0x00, 0x00, 0x00]),             # 0x100c jmp  0x1040 (tail)
    0x1020: bytes([0xC3]),
    0x1030: bytes([0xC3]),
    0x1040: bytes([0xC3]),
}


def _pe() -> PE:
    size = 0x2000
    img = bytearray(size)
    for rva, b in CODE.items():
        img[rva:rva + len(b)] = b
    return PE(path="synthetic", base=BASE, size=size, entry=0x1000, timestamp=0,
              sections=[Section(".text", 0x1000, 0x1000, IMAGE_SCN_MEM_EXECUTE | 0x40000000)],
              image=bytes(img), functions={0x1000: 0x1011, 0x1020: 0x1021})


def test_call_tail_and_lea_are_edges():
    r = walk.build(_pe())
    assert (0x1007, "call", 0x1020) in r.edges
    assert (0x100C, "tail", 0x1040) in r.edges
    assert (0x1000, "lea", 0x1030) in r.edges


def test_tail_target_has_a_referrer_returns_lacks():
    r = walk.build(_pe())
    assert all(callee != 0x1040 for _, _, callee, _ in r.returns.values())
    assert any(t == 0x1040 for _, _, t in r.edges)


def test_call_into_data_is_not_an_edge():
    # f1 @0x1000: call 0x3000 (a data section) ; ret
    pe = _pe()
    img = bytearray(pe.image)
    img[0x1000:0x1006] = bytes([0xE8, 0xFB, 0x1F, 0x00, 0x00, 0xC3])
    from gerald.x86.pe import Section
    pe = PE(path=pe.path, base=pe.base, size=0x4000, entry=pe.entry, timestamp=0,
            sections=pe.sections + [Section(".rdata", 0x3000, 0x1000, 0x40000000)],
            image=bytes(img) + bytes(0x2000), functions={0x1000: 0x1006})
    r = walk.build(pe)
    assert not any(t == 0x3000 for _, _, t in r.edges)


def test_entry_off_the_pdata_alignment_is_suspect():
    # f1 @0x1000 (.pdata 0x1000-0x100b): mov rax, imm64 (10 bytes: bytes 1..9 hold an imm) ; ret
    # a jmp elsewhere into 0x1004 (inside the imm) decodes on another alignment: flagged, 0x1000 is not
    pe = _pe()
    img = bytearray(pe.image)
    img[0x1000:0x100B] = bytes([0x48, 0xB8, 0x90, 0x90, 0xC3, 0x90, 0x90, 0x90, 0x90, 0x90, 0xC3])
    img[0x1020:0x1025] = bytes([0xE9, 0xDF, 0xFF, 0xFF, 0xFF])        # 0x1020: jmp 0x1004
    pe = PE(path=pe.path, base=pe.base, size=pe.size, entry=pe.entry, timestamp=0, sections=pe.sections,
            image=bytes(img), functions={0x1000: 0x100B, 0x1020: 0x1025})
    pe.index_functions()
    r = walk.build(pe)
    assert r.suspect.get(0x1004, ("",))[0] in ("misaligned", "overlap")
    assert 0x1000 not in r.suspect


def test_tsx_is_an_extension():
    pe = _pe()
    img = bytearray(pe.image)
    img[0x1000:0x1004] = bytes([0x0F, 0x01, 0xD5, 0xC3])        # xend ; ret
    pe = PE(path=pe.path, base=pe.base, size=pe.size, entry=pe.entry, timestamp=0, sections=pe.sections,
            image=bytes(img), functions={0x1000: 0x1004})
    r = walk.build(pe)
    assert r.needs.get(0x1000) == "TSX"


def test_opmask_is_avx512():
    pe = _pe()
    img = bytearray(pe.image)
    img[0x1000:0x1005] = bytes([0xC5, 0xFB, 0x93, 0xC1, 0xC3])   # kmovd eax, k1 ; ret
    pe = PE(path=pe.path, base=pe.base, size=pe.size, entry=pe.entry, timestamp=0, sections=pe.sections,
            image=bytes(img), functions={0x1000: 0x1005})
    assert walk.build(pe).needs.get(0x1000) == "AVX-512"


class _Translator:
    """Stands in for fexcheck: rejects the given rvas."""
    def __init__(self, no):
        self.no = no
    def __str__(self):
        return "test"
    def rejected(self, rvas):
        return {r: "invalid" for r in rvas if r in self.no}


def test_translator_replaces_the_encoding_guess():
    # xend (TSX by encoding) the translator accepts: no needs; a plain nop it rejects: needs
    pe = _pe()
    img = bytearray(pe.image)
    img[0x1000:0x1004] = bytes([0x0F, 0x01, 0xD5, 0xC3])        # f1: xend ; ret
    img[0x1010:0x1012] = bytes([0x90, 0xC3])                    # f2: nop ; ret
    pe = PE(path=pe.path, base=pe.base, size=pe.size, entry=pe.entry, timestamp=0, sections=pe.sections,
            image=bytes(img), functions={0x1000: 0x1004, 0x1010: 0x1012})
    r = walk.build(pe, translator=_Translator({0x1010}))
    assert 0x1000 not in r.needs and r.needs.get(0x1010) == "FEX-invalid"
    assert r.translator == "test" and 0x1010 in r.suspect


def test_data_export_is_not_walked():
    # an export at 0x1800, in a data section, holding bytes that decode (push rdx ; ret)
    pe = _pe()
    img = bytearray(pe.image)
    img[0x1800:0x1802] = bytes([0x52, 0xC3])
    pe = PE(path=pe.path, base=pe.base, size=pe.size, entry=pe.entry, timestamp=0,
            sections=[Section(".text", 0x1000, 0x800, IMAGE_SCN_MEM_EXECUTE | 0x40000000),
                      Section(".data", 0x1800, 0x800, 0x40000000)],
            image=bytes(img), functions=dict(pe.functions), exports={0x1800: "data_object"})
    r = walk.build(pe)
    assert 0x1800 not in r.entries


def test_checked_entry_running_into_rejected_code_is_suspect():
    # f1 @0x1000: nop ; nop ; ret. A listed entry at 0x1001 the walk makes no entry of; the translator rejects 0x1001
    pe = _pe()
    img = bytearray(pe.image)
    img[0x1000:0x1003] = bytes([0x90, 0x90, 0xC3])
    pe = PE(path=pe.path, base=pe.base, size=pe.size, entry=pe.entry, timestamp=0, sections=pe.sections,
            image=bytes(img), functions={0x1000: 0x1003})
    r = walk.build(pe, translator=_Translator({0x1001}), check=[0x1001])
    assert 0x1001 in r.suspect and 0x1001 not in r.entries
