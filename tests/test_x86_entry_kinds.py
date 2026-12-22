"""gerald.x86: an entry reached for several reasons keeps all of them, and the primary kind is the one a
dispatcher can land on. Regression for a return site that the walk met first as a jcc target: it was reported
as 'branch' (first reason wins), so a consumer treating branch targets as never looked up dropped a return site.
"""
from __future__ import annotations

from gerald.x86 import walk
from gerald.x86.pe import PE, Section, IMAGE_SCN_MEM_EXECUTE

BASE = 0x140000000

# f1 @0x1000:  test ecx,ecx ; jz 0x100a ; nop ; call f2 ; (0x100a) ret      f2 @0x1010: ret
CODE = {
    0x1000: bytes([0x85, 0xC9,                    # test ecx, ecx
                   0x74, 0x06,                    # jz   0x100a      -> 'branch' first
                   0x90,                          # nop
                   0xE8, 0x06, 0x00, 0x00, 0x00,  # call 0x1010      -> return site 0x100a
                   0xC3]),                        # 0x100a: ret
    0x1010: bytes([0xC3]),
}


def _pe() -> PE:
    size = 0x2000
    img = bytearray(size)
    for rva, b in CODE.items():
        img[rva:rva + len(b)] = b
    return PE(path="synthetic", base=BASE, size=size, entry=0x1000, timestamp=0,
              sections=[Section(".text", 0x1000, 0x1000, IMAGE_SCN_MEM_EXECUTE | 0x40000000)],
              image=bytes(img), functions={0x1000: 0x100B, 0x1010: 0x1011})


def test_return_site_outranks_branch():
    r = walk.build(_pe())
    assert r.kinds[0x100A] == {"branch", "return-site"}
    assert r.entries[0x100A] == "return-site"
    assert r.entries[0x1004] == "fallthrough"


def test_return_annotation():
    r = walk.build(_pe())
    site, how, callee, noreturn = r.returns[0x100A]
    assert (site, how, callee, noreturn) == (0x1005, "call", 0x1010, False)


def test_priority_helpers():
    assert walk.kind_rank("return-site") < walk.kind_rank("branch") < walk.kind_rank("fallthrough")
    assert "return-site" in walk.LOOKUP_KINDS and "branch" not in walk.LOOKUP_KINDS


def test_sweep_finds_return_sites_the_walk_missed():
    # f3 @0x1020: jmp [rip+0] (unresolvable indirect jump: the walk stops) ; then unreached: call f2 ; ret
    pe = _pe()
    img = bytearray(pe.image)
    code = bytes([0xFF, 0x25, 0x00, 0x00, 0x00, 0x00,   # 0x1020 jmp qword [rip+0] -> reads 8 bytes of code below
                  0xE8, 0xE5, 0xFF, 0xFF, 0xFF,         # 0x1026 call 0x1010 (rel -0x1b)
                  0xC3])                                # 0x102b ret
    img[0x1020:0x1020 + len(code)] = code
    pe = PE(path=pe.path, base=pe.base, size=pe.size, entry=pe.entry, timestamp=0, sections=pe.sections,
            image=bytes(img), functions={**pe.functions, 0x1020: 0x102C})
    r = walk.build(pe)
    assert r.entries.get(0x102B) == "return-site"
    assert r.returns[0x102B] == (0x1026, "sweep", 0x1010, False)
