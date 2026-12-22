"""PE32+ (x86-64 Windows) image loader for the x86-64 walker.

Maps a PE file the way the Windows loader lays it out in memory (at its
preferred base, so no relocation is applied) and exposes the tables a
code walker seeds from:

- `functions`: .pdata RUNTIME_FUNCTION ranges of primary entries. On x64
  every non-leaf function (and most leaf ones MSVC emits) has one, so this
  is a near complete list of function starts. Its end is only the end of
  the primary entry: MSVC splits many functions into a primary entry (often
  just the prologue) plus chained unwind entries for the body and any cold
  code, kept in `fragments`.
- `chunks`, `extent()`, `function_of()`: the whole function. `chunks[f]` is
  every range of function f (primary and fragments, sorted); `extent(f)` is
  the contiguous span from f through the fragments that directly follow it;
  `function_of(rva)` names the function an address belongs to.
- `exports`, `entry`: named / documented entry points.
- `imports`: IAT slot RVA -> "dll!name", so a `call [rip+slot]` can be
  named and treated as an external call.
- `relocs`: RVAs of 64-bit absolute pointers (vtables, function-pointer
  tables, data pointers). A relocated pointer that lands in code is an
  address-taken function.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

IMAGE_SCN_MEM_EXECUTE = 0x20000000
IMAGE_SCN_MEM_WRITE = 0x80000000
UNW_FLAG_CHAININFO = 0x4


@dataclass
class Section:
    name: str
    rva: int
    size: int
    characteristics: int

    @property
    def executable(self) -> bool:
        return bool(self.characteristics & IMAGE_SCN_MEM_EXECUTE)

    @property
    def writable(self) -> bool:
        return bool(self.characteristics & IMAGE_SCN_MEM_WRITE)


@dataclass
class PE:
    path: str
    base: int
    size: int
    entry: int                                   # RVA
    timestamp: int
    sections: list[Section]
    image: bytes                                 # the mapped image, size bytes
    functions: dict[int, int] = field(default_factory=dict)       # begin RVA -> end RVA (primary entries)
    fragments: dict[int, tuple[int, int]] = field(default_factory=dict)  # chained begin -> (end, primary begin)
    chunks: dict[int, list[tuple[int, int]]] = field(default_factory=dict)  # primary begin -> all its ranges, sorted
    ranges: list[tuple[int, int, int]] = field(default_factory=list)       # every .pdata range (begin, end, primary), sorted
    exports: dict[int, str] = field(default_factory=dict)         # RVA -> name
    imports: dict[int, str] = field(default_factory=dict)         # IAT slot RVA -> "dll!name"
    relocs: list[int] = field(default_factory=list)               # RVAs of DIR64 pointers

    def code_ranges(self) -> list[tuple[int, int]]:
        return [(s.rva, s.rva + s.size) for s in self.sections if s.executable]

    def is_code(self, rva: int) -> bool:
        return any(s.executable and s.rva <= rva < s.rva + s.size for s in self.sections)

    def section_of(self, rva: int) -> Section | None:
        for s in self.sections:
            if s.rva <= rva < s.rva + s.size:
                return s
        return None

    def u32(self, rva: int) -> int:
        return struct.unpack_from("<I", self.image, rva)[0]

    def u64(self, rva: int) -> int:
        return struct.unpack_from("<Q", self.image, rva)[0]

    def index_functions(self) -> None:
        """Build `chunks` and `ranges` from `functions` and `fragments` (load() does this; call it again after
        changing either)."""
        rng = [(b, e, b) for b, e in self.functions.items()] + [(b, e, o) for b, (e, o) in self.fragments.items()]
        rng.sort()
        self.ranges = rng
        self._rng_begin = [r[0] for r in rng]
        self.chunks = {}
        for b, e, o in rng:
            self.chunks.setdefault(o, []).append((b, e))

    def function_of(self, rva: int) -> int | None:
        """The primary begin RVA of the function whose .pdata ranges contain rva, or None."""
        import bisect
        if not hasattr(self, '_rng_begin'):
            self.index_functions()
        i = bisect.bisect_right(self._rng_begin, rva) - 1
        if i >= 0 and self.ranges[i][0] <= rva < self.ranges[i][1]:
            return self.ranges[i][2]
        return None

    def extent(self, f: int) -> tuple[int, int]:
        """(begin, end) of function f as one contiguous span: its primary entry plus the fragments of f that
        follow it without a gap. Fragments elsewhere (cold code) are in chunks[f] but not in the extent."""
        if not self.chunks:
            self.index_functions()
        end = self.functions[f]
        for b, e in self.chunks.get(f, ()):
            if b == end:
                end = e
        return f, end

    def code_pointers(self) -> set[int]:
        """RVAs of code that some relocated pointer refers to (address-taken)."""
        out = set()
        for r in self.relocs:
            if r + 8 > self.size:
                continue
            t = self.u64(r) - self.base
            if 0 <= t < self.size and self.is_code(t):
                out.add(t)
        return out


def load(path: str) -> PE:
    d = open(path, "rb").read()
    pe = struct.unpack_from("<I", d, 0x3C)[0]
    if d[pe:pe + 4] != b"PE\0\0":
        raise ValueError(f"{path}: not a PE file")
    nsec, timestamp = struct.unpack_from("<H", d, pe + 6)[0], struct.unpack_from("<I", d, pe + 8)[0]
    osz = struct.unpack_from("<H", d, pe + 20)[0]
    opt = pe + 24
    if struct.unpack_from("<H", d, opt)[0] != 0x20B:
        raise ValueError(f"{path}: not PE32+ (x86-64)")
    entry = struct.unpack_from("<I", d, opt + 16)[0]
    base = struct.unpack_from("<Q", d, opt + 24)[0]
    size = struct.unpack_from("<I", d, opt + 56)[0]
    ndirs = struct.unpack_from("<I", d, opt + 108)[0]

    def ddir(i: int) -> tuple[int, int]:
        return struct.unpack_from("<II", d, opt + 112 + 8 * i) if i < ndirs else (0, 0)

    img = bytearray(size)
    hdr_size = struct.unpack_from("<I", d, opt + 60)[0]
    img[:hdr_size] = d[:hdr_size]
    sections = []
    for i in range(nsec):
        s = opt + osz + 40 * i
        name = d[s:s + 8].rstrip(b"\0").decode(errors="replace")
        vsz, va, rsz, rp = struct.unpack_from("<IIII", d, s + 8)
        ch = struct.unpack_from("<I", d, s + 36)[0]
        n = min(rsz, vsz) if vsz else rsz
        img[va:va + n] = d[rp:rp + n]
        sections.append(Section(name, va, max(vsz, rsz), ch))
    p = PE(path, base, size, entry, timestamp, sections, bytes(img))

    # .pdata: RUNTIME_FUNCTION {begin, end, unwind info}
    rva, sz = ddir(3)
    chained = []
    for o in range(rva, rva + sz - 11, 12):
        b, e, u = struct.unpack_from("<III", img, o)
        if not b:
            continue
        flags = img[u] >> 3 if u < size else 0
        if flags & UNW_FLAG_CHAININFO:
            # the parent RUNTIME_FUNCTION follows the (even-padded) unwind codes
            ncodes = img[u + 2]
            parent = u + 4 + 2 * ((ncodes + 1) & ~1)
            chained.append((b, e, struct.unpack_from("<I", img, parent)[0]))
        else:
            p.functions[b] = e
    chain_parent = {cb: pb for cb, ce, pb in chained}
    for b, e, parent in chained:
        seen = 0
        while parent not in p.functions and parent in chain_parent and seen < 16:   # chains can nest
            parent = chain_parent[parent]
            seen += 1
        p.fragments[b] = (e, parent)
    p.index_functions()

    # exports
    rva, sz = ddir(0)
    if rva:
        n_funcs, n_names, a_funcs, a_names, a_ords = struct.unpack_from("<IIIII", img, rva + 20)
        names = {}
        for i in range(n_names):
            nm = struct.unpack_from("<I", img, a_names + 4 * i)[0]
            ordi = struct.unpack_from("<H", img, a_ords + 2 * i)[0]
            names[ordi] = img[nm:img.index(b"\0", nm)].decode(errors="replace")
        for i in range(n_funcs):
            f = struct.unpack_from("<I", img, a_funcs + 4 * i)[0]
            if f and not (rva <= f < rva + sz):    # skip forwarders
                p.exports[f] = names.get(i, f"#{i}")

    # imports: descriptors {OriginalFirstThunk, TimeDateStamp, ForwarderChain, Name, FirstThunk}
    rva, sz = ddir(1)
    o = rva
    while rva and o + 20 <= size:
        oft, _, _, nm, ft = struct.unpack_from("<IIIII", img, o)
        if not (oft or nm or ft):
            break
        dll = img[nm:img.index(b"\0", nm)].decode(errors="replace").lower()
        lookup = oft or ft
        k = 0
        while True:
            t = struct.unpack_from("<Q", img, lookup + 8 * k)[0]
            if not t:
                break
            name = f"#{t & 0xFFFF}" if t >> 63 else img[(t & 0x7FFFFFFF) + 2:img.index(b"\0", (t & 0x7FFFFFFF) + 2)].decode(errors="replace")
            p.imports[ft + 8 * k] = f"{dll}!{name}"
            k += 1
        o += 20

    # base relocations: IMAGE_REL_BASED_DIR64 (type 10)
    rva, sz = ddir(5)
    o = rva
    while o < rva + sz:
        page, bsz = struct.unpack_from("<II", img, o)
        if bsz < 8:
            break
        for k in range((bsz - 8) // 2):
            e = struct.unpack_from("<H", img, o + 8 + 2 * k)[0]
            if e >> 12 == 10:
                p.relocs.append(page + (e & 0xFFF))
        o += bsz
    return p
