"""ROM function reads/writes from C prototypes + the RV32 ABI.

Joins `rom_symbols.py` (address → name from linker scripts) with ESP-IDF
header declarations (name → prototype) so each known ROM call can carry:

    reads:  registers / variable refs the caller must supply
    writes: registers / variable refs the callee changes

Values are plain strings: `a0`..`a7` for argument/return registers, and
`[a0]`-style memory refs when a non-const pointer parameter is an obvious
write target (libc memset/memcpy/strcpy family). No invented names for
WiFi PP/LMAC symbols that have addresses but no published C headers.

Usage:
    from gerald.rom_abi import rom_func_io, rom_prototype
    rom_func_io(0x400004b8)
    # -> {"c": "void *memset(...)", "reads": ["a0","a1","a2"],
    #     "writes": ["a0", "[a0]"], "source": "rom_header"}
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from gerald.rom_symbols import idf_root, rom_symbol_name

# RV32 ABI argument registers in order. 64-bit types consume two slots;
# handled via _ARG_SLOTS heuristics below, not full C type lowering.
_ARG_REGS = [f"a{i}" for i in range(8)]

# libc / libgcc shapes not declared in esp_rom headers (standard C / GCC).
_HARDCODED: dict[str, dict] = {
    "memcpy": dict(
        c="void *memcpy(void *dst, const void *src, size_t n)",
        reads=["a0", "a1", "a2", "[a1]"],
        writes=["a0", "[a0]"],
    ),
    "memmove": dict(
        c="void *memmove(void *dst, const void *src, size_t n)",
        reads=["a0", "a1", "a2", "[a1]"],
        writes=["a0", "[a0]"],
    ),
    "memset": dict(
        c="void *memset(void *s, int c, size_t n)",
        reads=["a0", "a1", "a2"],
        writes=["a0", "[a0]"],
    ),
    "bzero": dict(
        c="void bzero(void *s, size_t n)",
        reads=["a0", "a1"],
        writes=["[a0]"],
    ),
    "strlen": dict(
        c="size_t strlen(const char *s)",
        reads=["a0", "[a0]"],
        writes=["a0"],
    ),
    "strcpy": dict(
        c="char *strcpy(char *dst, const char *src)",
        reads=["a0", "a1", "[a1]"],
        writes=["a0", "[a0]"],
    ),
    "strncpy": dict(
        c="char *strncpy(char *dst, const char *src, size_t n)",
        reads=["a0", "a1", "a2", "[a1]"],
        writes=["a0", "[a0]"],
    ),
    "strcmp": dict(
        c="int strcmp(const char *s1, const char *s2)",
        reads=["a0", "a1", "[a0]", "[a1]"],
        writes=["a0"],
    ),
    "strcat": dict(
        c="char *strcat(char *dst, const char *src)",
        reads=["a0", "a1", "[a0]", "[a1]"],
        writes=["a0", "[a0]"],
    ),
    "itoa": dict(
        c="char *itoa(int value, char *str, int base)",
        reads=["a0", "a1", "a2"],
        writes=["a0", "[a1]"],
    ),
    # libgcc 64-bit divide: args in a0/a1 + a2/a3, result in a0/a1
    "__udivdi3": dict(
        c="uint64_t __udivdi3(uint64_t n, uint64_t d)",
        reads=["a0", "a1", "a2", "a3"],
        writes=["a0", "a1"],
    ),
    "__umoddi3": dict(
        c="uint64_t __umoddi3(uint64_t n, uint64_t d)",
        reads=["a0", "a1", "a2", "a3"],
        writes=["a0", "a1"],
    ),
    "__divdi3": dict(
        c="int64_t __divdi3(int64_t n, int64_t d)",
        reads=["a0", "a1", "a2", "a3"],
        writes=["a0", "a1"],
    ),
    "__moddi3": dict(
        c="int64_t __moddi3(int64_t n, int64_t d)",
        reads=["a0", "a1", "a2", "a3"],
        writes=["a0", "a1"],
    ),
    "__ctzsi2": dict(
        c="int __ctzsi2(int x)",
        reads=["a0"],
        writes=["a0"],
    ),
    "__ffssi2": dict(
        c="int __ffssi2(int x)",
        reads=["a0"],
        writes=["a0"],
    ),
}

# Strip /* */ and // comments, collapse whitespace for regex scanning.
_COMMENT_BLOCK = re.compile(r"/\*.*?\*/", re.DOTALL)
_COMMENT_LINE = re.compile(r"//.*?$", re.MULTILINE)
# ret_type name ( args ) ;
# ret_type may include *, spaces, and simple tokens; name is the last ident
# before '('. Avoid matching macros/typedefs by requiring a trailing ';'.
_PROTO_RE = re.compile(
    r"(?P<ret>[\w\s\*]+?)\b(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*"
    r"\((?P<args>[^;]*?)\)\s*;",
    re.MULTILINE,
)

_WIDE_TYPE = re.compile(
    r"\b(u?int64_t|uint64|int64|long\s+long|unsigned\s+long\s+long|"
    r"long\s+double|double)\b",
    re.IGNORECASE,
)


def _header_roots(root: Path) -> list[Path]:
    return [
        root / "components/esp_rom/esp32c5/include/esp32c5/rom",
        root / "components/esp_rom/include",
        root / "components/esp_hal_wdt/include",
    ]


def _strip_comments(text: str) -> str:
    text = _COMMENT_BLOCK.sub(" ", text)
    text = _COMMENT_LINE.sub(" ", text)
    return text


def _split_params(args: str) -> list[str]:
    """Split a parameter list on top-level commas (ROM headers are flat)."""
    args = args.strip()
    if not args or args == "void":
        return []
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in args:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return [p for p in parts if p]


def _param_slots(param: str) -> int:
    """How many aN registers this parameter consumes on RV32."""
    if param.strip() == "...":
        return 0
    # pointer / array decays to one register
    if "*" in param or "[" in param:
        return 1
    if _WIDE_TYPE.search(param):
        return 2
    return 1


def _is_const_ptr(param: str) -> bool:
    return "*" in param and re.search(r"\bconst\b", param) is not None


def _is_ptr(param: str) -> bool:
    return "*" in param or "[" in param


def _ret_is_void(ret: str) -> bool:
    return ret.strip().rstrip("*").strip() == "void" and "*" not in ret


def _ret_slots(ret: str) -> int:
    if _ret_is_void(ret):
        return 0
    if "*" in ret:
        return 1
    if _WIDE_TYPE.search(ret):
        return 2
    return 1


def prototype_to_io(name: str, ret: str, args: str) -> dict:
    """Lower one C prototype to reads/writes under the RV32 ABI."""
    params = _split_params(args)
    reads: list[str] = []
    mem_writes: list[str] = []
    reg_i = 0
    variadic = False
    for p in params:
        if p.strip() == "...":
            variadic = True
            break
        slots = _param_slots(p)
        for slot in range(slots):
            if reg_i >= len(_ARG_REGS):
                break
            reg = _ARG_REGS[reg_i]
            reads.append(reg)
            # Memory effects for pointer args: const → read [*], else write [*]
            # (only annotate the first register of a pointer arg).
            if slot == 0 and _is_ptr(p):
                mem = f"[{reg}]"
                if _is_const_ptr(p):
                    if mem not in reads:
                        reads.append(mem)
                elif mem not in mem_writes:
                    mem_writes.append(mem)
            reg_i += 1

    # Return value lands in a0 (and a1 for 64-bit); keep those first.
    writes = _ARG_REGS[: _ret_slots(ret)] + mem_writes
    c = f"{ret.strip()} {name}({args.strip()})"
    out = {"c": c, "reads": reads, "writes": writes, "source": "rom_header"}
    if variadic:
        out["variadic"] = True
    return out


@lru_cache(maxsize=1)
def load_rom_prototypes() -> dict[str, dict]:
    """Parse ESP-IDF ROM/HAL headers into name → {c, reads, writes, source}."""
    root = idf_root()
    found: dict[str, dict] = dict(_HARDCODED)
    # Mark hardcoded with their source
    for v in found.values():
        v.setdefault("source", "hardcoded")

    if root is None:
        return found

    paths: list[Path] = []
    for d in _header_roots(root):
        if d.is_dir():
            paths.extend(sorted(d.rglob("*.h")))

    for path in paths:
        try:
            text = _strip_comments(path.read_text(errors="replace"))
        except OSError:
            continue
        for m in _PROTO_RE.finditer(text):
            name = m.group("name")
            # Skip obvious non-functions / noise
            if name in {"if", "while", "for", "switch", "return", "sizeof"}:
                continue
            ret = m.group("ret").strip()
            # typedef / struct noise: return side shouldn't be empty or 'struct'
            if not ret or ret.split()[0] in {"typedef", "struct", "enum", "union"}:
                continue
            args = " ".join(m.group("args").split())
            # Prefer the first declaration; hardcoded libc wins over headers.
            if name in found and found[name].get("source") == "hardcoded":
                continue
            if name not in found:
                found[name] = prototype_to_io(name, ret, args)
    return found


def rom_prototype(name: str) -> dict | None:
    return load_rom_prototypes().get(name)


def rom_func_io(addr: int) -> dict | None:
    """Interface contract for a ROM address, or None if unknown/no prototype."""
    name = rom_symbol_name(addr)
    if not name:
        return None
    proto = rom_prototype(name)
    if not proto:
        return {"c": None, "reads": [], "writes": [], "source": "rom_name_only", "name": name}
    return {**proto, "name": name}


if __name__ == "__main__":
    protos = load_rom_prototypes()
    print(f"{len(protos)} prototypes loaded (idf_root={idf_root()})")
    for addr in (
        0x40000018, 0x400004b8, 0x400006c4, 0x40000024, 0x40000a08,
        0x400003ac, 0x400003b0, 0x400003c4, 0x40000eb4,
    ):
        io = rom_func_io(addr)
        print(f"  {hex(addr)}: {io}")
