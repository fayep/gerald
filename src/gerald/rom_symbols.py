"""ESP32-C5 mask ROM symbol table, parsed from ESP-IDF linker scripts.

Ground truth addresses come from:
  - components/esp_rom/esp32c5/ld/*.ld
  - components/esp_hal_wdt/esp32c5/rom.wdt.ld  (WDT HAL ROM impl — not under esp_rom/)
  - any other components/**/esp32c5/rom*.ld

Both ESP-IDF syntaxes are handled: plain `name = 0x...;` and
`PROVIDE ( name = 0x... );`.

IDF root resolution order:
  1. ESP_IDF_PATH env
  2. IDF_PATH env
  3. common local checkouts (Downloads/esp-idf-master, ~/esp/esp-idf, ...)

Usage:
    from gerald.rom_symbols import rom_symbol_name, load_rom_symbols, idf_root
    rom_symbol_name(0x400006c4)  # -> "Cache_Set_IDROM_MMU_Size"
    rom_symbol_name(0x400003c4)  # -> "wdt_hal_feed"  (from rom.wdt.ld)
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from functools import lru_cache

_PLAIN_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(0x[0-9a-fA-F]+)\s*;", re.MULTILINE)
_PROVIDE_RE = re.compile(r"PROVIDE\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(0x[0-9a-fA-F]+)\s*\)")

_CANDIDATE_ROOTS = (
    Path("/Users/faye/Downloads/esp-idf-master"),
    Path.home() / "esp" / "esp-idf",
    Path.home() / "Downloads" / "esp-idf-master",
    Path.home() / "Downloads" / "esp-idf",
)


def idf_root() -> Path | None:
    """Locate an ESP-IDF tree that has esp32c5 ROM linker scripts."""
    for key in ("ESP_IDF_PATH", "IDF_PATH"):
        raw = os.environ.get(key)
        if raw:
            p = Path(raw).expanduser()
            if (p / "components/esp_rom/esp32c5/ld").is_dir():
                return p
    for p in _CANDIDATE_ROOTS:
        if (p / "components/esp_rom/esp32c5/ld").is_dir():
            return p
    return None


def _ld_files(root: Path) -> list[Path]:
    files: list[Path] = []
    primary = root / "components/esp_rom/esp32c5/ld"
    if primary.is_dir():
        files.extend(sorted(primary.glob("*.ld")))
    # HAL ROM impls live outside esp_rom (WDT is the known C5 case).
    for path in sorted(root.glob("components/**/esp32c5/rom*.ld")):
        if path not in files:
            files.append(path)
    return files


@lru_cache(maxsize=1)
def load_rom_symbols() -> dict[int, str]:
    """Parse ROM *.ld files once (cached) into an address → name dict.

    If the same address has multiple names, the FIRST one found wins —
    files are processed in sorted order for determinism.
    """
    root = idf_root()
    symbols: dict[int, str] = {}
    if root is None:
        return symbols
    for path in _ld_files(root):
        text = path.read_text(errors="replace")
        for regex in (_PLAIN_RE, _PROVIDE_RE):
            for name, addr_str in regex.findall(text):
                addr = int(addr_str, 16)
                symbols.setdefault(addr, name)
    return symbols


def rom_symbol_name(addr: int) -> str | None:
    """Look up a real ROM function name for addr, or None if unpublished."""
    return load_rom_symbols().get(addr)


def is_rom_addr(addr: int) -> bool:
    """True if addr is a known published ROM symbol (safe to treat as a leaf)."""
    return addr in load_rom_symbols()


if __name__ == "__main__":
    root = idf_root()
    syms = load_rom_symbols()
    print(f"idf_root={root}")
    print(f"{len(syms)} ROM symbols loaded")
    for a in (0x400006c4, 0x400003ac, 0x400003b0, 0x400003b4, 0x400003c4):
        print(f"  {hex(a)} -> {rom_symbol_name(a)}")
