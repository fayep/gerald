"""Enumerate struct field offsets by tracing the code that constructs them.

Finds every load from a source buffer and store into a destination region
during a Unicorn run — the STDLIB_OFFSETS lesson: don't guess layouts,
watch the constructor.

Typical fileload use (download-task struct built at sp+8 from MQTT msg)::

    gerald fields 0x4201a0ee --source-size 0x500 --dest-sp 8 --dest-size 0x4b0 \\
        --fill-play

Reports:
  - dest writes (offset, size, pc, value or copy range)
  - source reads
  - provenance: when source is filled with a unique pattern, which
    source offsets appear at which dest offsets after the run
"""
from __future__ import annotations

import argparse
import struct
from collections import defaultdict

from unicorn import (
    UC_HOOK_CODE, UC_HOOK_MEM_READ, UC_HOOK_MEM_WRITE,
    UC_HOOK_MEM_UNMAPPED, UC_HOOK_INTR, UC_MEM_FETCH_UNMAPPED, UcError,
)
from unicorn.riscv_const import (
    UC_RISCV_REG_A0, UC_RISCV_REG_RA, UC_RISCV_REG_SP, UC_RISCV_REG_GP,
    UC_RISCV_REG_PC, UC_RISCV_REG_S0,
)

from gerald.cave import CaveEmulator, PAGE
from gerald.heap import HeapAllocator
from gerald.stdlib import install_rom_libc_stubs
from gerald.targets.default import (
    GP_VALUE, SENTINEL, MALLOC_VAS, IDLE_TERMINUS_VA,
)


class _Done(Exception):
    def __init__(self, why: str):
        self.why = why


def _pattern_byte(offset: int) -> int:
    """Unique-ish marker so dest scans can recover source offsets."""
    return (0xA0 + (offset * 131)) & 0xFF


def fill_pattern(uc, base: int, size: int) -> None:
    uc.mem_write(base, bytes(_pattern_byte(i) for i in range(size)))


def fill_play_message(uc, base: int, size: int = 0x500) -> None:
    """Minimal binary MQTT/fileload message for play, on top of a pattern.

    Layout from play JSON parser @0x42016166 (BSS msg @0x408271e0):
      +1..+6  MAC bytes (for taskid sprintf)
      +7      type byte (4 = play)
      +0x28   port (u16/u32 valueint) → dest+0x40
      +0x2c   host C-string (64B) → dest+0x00
      +0x6c   imgurl C-string (0x400B) → dest+0x5a

    JSON shape: data.host / data.port / data.imgs[0].imgurl.
    """
    fill_pattern(uc, base, size)
    mac = bytes.fromhex("AABBCCDDEEFF")
    uc.mem_write(base + 1, mac)
    uc.mem_write(base + 7, bytes([4]))
    uc.mem_write(base + 0x28, (18080).to_bytes(4, "little"))
    host = b"192.168.51.7\x00"
    path = b"/dl/AABBCCDDEEFF/sample-p.bin\x00"
    uc.mem_write(base + 0x2c, host + bytes(64 - len(host)))
    uc.mem_write(base + 0x6c, path + bytes(0x400 - len(path)))


def enumerate_fields(
    entry_va: int,
    *,
    source_va: int = 0x3f810000,
    source_size: int = 0x500,
    dest_sp: int = 8,
    dest_size: int = 0x4b0,
    gp: int = GP_VALUE,
    max_insns: int = 80_000,
    firmware: str = "firmware.bin",
    checkpoint: str | None = None,
    stub_return0: list[int] | None = None,
    fill_play: bool = False,
    stub_dispatch: int | None = 0x42025eaa,
) -> dict:
    """Run constructor; return access + provenance report dict."""
    from gerald.checkpoint import (
        apply_checkpoint, install_checkpoint_stubs, load_checkpoint,
    )

    emu = CaveEmulator(firmware)
    uc = emu.uc

    ckpt = None
    if checkpoint:
        ckpt = load_checkpoint(checkpoint)
        if "gp" in ckpt:
            gp = ckpt["gp"]

    install_rom_libc_stubs(emu, echo=False)
    heap = HeapAllocator(emu, echo=False)
    for va in MALLOC_VAS:
        heap.install(va)

    if ckpt:
        install_checkpoint_stubs(emu, ckpt, echo=True)
    for va in stub_return0 or []:
        def _ret0(e, _=va):
            e.uc.reg_write(UC_RISCV_REG_A0, 0)
            e.uc.reg_write(UC_RISCV_REG_PC, e.uc.reg_read(UC_RISCV_REG_RA))
        emu.stub(va, _ret0)
        print(f"[stub] 0x{va:x} -> return 0 (cli)")

    # FreeRTOS list helpers (same scene as fileload play checkpoint)
    for va in (0x40813ef0, 0x40814cd8):
        if va not in {a for a, _ in (ckpt or {}).get("stubs", [])}:
            def _void(e, _=va):
                e.uc.reg_write(UC_RISCV_REG_PC, e.uc.reg_read(UC_RISCV_REG_RA))
            emu.stub(va, _void)
            print(f"[stub] 0x{va:x} -> void return")

    # Don't recurse into fileload_dispatch while mapping the constructor.
    if stub_dispatch is not None:
        def _disp(e):
            e.uc.reg_write(UC_RISCV_REG_A0, 0)
            e.uc.reg_write(UC_RISCV_REG_PC, e.uc.reg_read(UC_RISCV_REG_RA))
        emu.stub(stub_dispatch, _disp)
        print(f"[stub] 0x{stub_dispatch:x} -> return 0 (dispatch, avoid recurse)")

    uc.reg_write(UC_RISCV_REG_GP, gp)
    if ckpt:
        apply_checkpoint(emu, ckpt)

    # Source message buffer
    page = source_va & ~(PAGE - 1)
    end = source_va + source_size
    while page < end:
        emu.map_ephemeral(page, b"\x00" * PAGE)
        page += PAGE
    if fill_play:
        fill_play_message(uc, source_va, source_size)
    else:
        fill_pattern(uc, source_va, source_size)

    uc.reg_write(UC_RISCV_REG_A0, source_va)

    dest_base_box: list[int | None] = [None]
    dest_writes: list[tuple[int, int, int, bytes]] = []  # off, size, pc, data
    source_reads: list[tuple[int, int, int]] = []  # off, size, pc
    # merge key: (off) -> list of (size, pc)
    write_pcs: dict[int, list[tuple[int, int]]] = defaultdict(list)
    read_pcs: dict[int, list[tuple[int, int]]] = defaultdict(list)

    def resolve_dest_base():
        if dest_base_box[0] is None:
            sp = uc.reg_read(UC_RISCV_REG_SP)
            dest_base_box[0] = (sp + dest_sp) & 0xFFFFFFFF
        return dest_base_box[0]

    def on_write(uc_, access, address, size, value, data):
        base = resolve_dest_base()
        if base <= address < base + dest_size:
            off = address - base
            raw = value.to_bytes(size, "little") if size <= 8 else bytes(uc.mem_read(address, size))
            # for size>4 unicorn still passes value truncated; re-read
            try:
                raw = bytes(uc.mem_read(address, size))
            except UcError:
                pass
            pc = uc.reg_read(UC_RISCV_REG_PC)
            dest_writes.append((off, size, pc, raw))
            write_pcs[off].append((size, pc))

    def on_read(uc_, access, address, size, value, data):
        if source_va <= address < source_va + source_size:
            off = address - source_va
            pc = uc.reg_read(UC_RISCV_REG_PC)
            source_reads.append((off, size, pc))
            read_pcs[off].append((size, pc))

    def unmapped(uc_, access, address, size, value, data):
        page_ = address & ~(PAGE - 1)
        try:
            uc.mem_map(page_, PAGE)
        except UcError:
            pass
        if access == UC_MEM_FETCH_UNMAPPED:
            uc.mem_write(page_, b"\x82\x80" * (PAGE // 2))
        else:
            uc.mem_write(page_, b"\x00" * PAGE)
        return True

    uc.hook_add(UC_HOOK_MEM_WRITE, on_write)
    uc.hook_add(UC_HOOK_MEM_READ, on_read)
    uc.hook_add(UC_HOOK_MEM_UNMAPPED, unmapped)
    uc.hook_add(UC_HOOK_INTR, lambda *a: None)
    uc.hook_add(
        UC_HOOK_CODE,
        lambda u, a, s, d: (_ for _ in ()).throw(_Done("idle"))
        if a == IDLE_TERMINUS_VA else None,
    )

    # Capture dest base right after prologue-ish: first time sp is used with our off
    def boot_hook(uc_, address, size, data):
        if dest_base_box[0] is None and address != entry_va:
            # once we're past the very first insn, sp should be framed
            resolve_dest_base()
    uc.hook_add(UC_HOOK_CODE, boot_hook)

    uc.reg_write(UC_RISCV_REG_RA, SENTINEL)
    emu.stub(SENTINEL, lambda e: (_ for _ in ()).throw(_Done("returned")))

    why = "cap"
    try:
        uc.emu_start(entry_va, 0, count=max_insns)
    except _Done as e:
        why = e.why
    except UcError as e:
        why = f"error: {e} @ {hex(uc.reg_read(UC_RISCV_REG_PC))}"

    dest_base = dest_base_box[0] or 0
    dest_bytes = bytes(uc.mem_read(dest_base, dest_size)) if dest_base else b""

    # Provenance: for each dest byte, if it matches pattern(source_off), record it
    provenance: dict[int, int] = {}
    runs: list[tuple[int, int, int]] = []  # dest_off, source_off, length
    if dest_bytes:
        i = 0
        while i < len(dest_bytes):
            matched = None
            for src_off in range(source_size):
                if dest_bytes[i] == _pattern_byte(src_off):
                    # extend run
                    length = 0
                    while (
                        i + length < len(dest_bytes)
                        and src_off + length < source_size
                        and dest_bytes[i + length] == _pattern_byte(src_off + length)
                    ):
                        length += 1
                    if length >= 2:  # ignore single-byte coincidences
                        matched = (src_off, length)
                        break
            if matched:
                src_off, length = matched
                runs.append((i, src_off, length))
                for k in range(length):
                    provenance[i + k] = src_off + k
                i += length
            else:
                i += 1

    return {
        "why": why,
        "source_va": source_va,
        "dest_base": dest_base,
        "dest_sp": dest_sp,
        "write_pcs": write_pcs,
        "read_pcs": read_pcs,
        "dest_writes": dest_writes,
        "source_reads": source_reads,
        "provenance_runs": runs,
        "dest_bytes": dest_bytes,
    }


def _merge_offsets(pcs: dict[int, list[tuple[int, int]]]) -> list[tuple[int, int, list[int]]]:
    """Merge adjacent offsets into (start, end_exclusive, sample_pcs)."""
    if not pcs:
        return []
    offs = sorted(pcs)
    ranges = []
    start = offs[0]
    end = offs[0] + max(sz for sz, _ in pcs[offs[0]])
    sample = [pcs[offs[0]][0][1]]
    for off in offs[1:]:
        sz = max(s for s, _ in pcs[off])
        if off <= end:
            end = max(end, off + sz)
            if len(sample) < 3:
                sample.append(pcs[off][0][1])
        else:
            ranges.append((start, end, sample))
            start, end, sample = off, off + sz, [pcs[off][0][1]]
    ranges.append((start, end, sample))
    return ranges


def print_report(rep: dict) -> None:
    print(f"--- fields: terminus={rep['why']} ---")
    print(f"source @ 0x{rep['source_va']:x}")
    print(f"dest   @ 0x{rep['dest_base']:x} (sp+{rep['dest_sp']})")
    print()
    print("Destination writes (merged):")
    for start, end, pcs in _merge_offsets(rep["write_pcs"]):
        pc_s = ", ".join(hex(p) for p in pcs)
        print(f"  dest+0x{start:03x}..+0x{end:03x}  ({end - start}B)  via {pc_s}")
    print()
    print("Source reads (merged):")
    for start, end, pcs in _merge_offsets(rep["read_pcs"]):
        pc_s = ", ".join(hex(p) for p in pcs)
        print(f"  src+0x{start:03x}..+0x{end:03x}  ({end - start}B)  via {pc_s}")
    print()
    print("Provenance (pattern runs ≥2B: dest <- source):")
    if not rep["provenance_runs"]:
        print("  (none — immediates/sprintf output won't match source pattern)")
    for d_off, s_off, length in rep["provenance_runs"]:
        print(
            f"  dest+0x{d_off:03x}..+0x{d_off + length:03x}  "
            f"<-  src+0x{s_off:03x}..+0x{s_off + length:03x}  ({length}B)"
        )
    # Non-zero islands in dest (catches memcpy regions write-hooks may coalesce oddly)
    db = rep["dest_bytes"]
    print()
    print("Destination non-zero islands (post-run scan):")
    i = 0
    n = len(db)
    while i < n:
        while i < n and db[i] == 0:
            i += 1
        if i >= n:
            break
        j = i
        while j < n and db[j] != 0:
            j += 1
        sample = db[i:min(i + 24, j)]
        print(f"  dest+0x{i:03x}..+0x{j:03x}  ({j - i}B)  head={sample!r}")
        i = j

    if len(db) > 0x494 + 4:
        t = struct.unpack_from("<I", db, 0x494)[0]
        print()
        print(f"Spot checks: dest+0x494 type={t} dest+0x40 u16={struct.unpack_from('<H', db, 0x40)[0]}")
        if len(db) > 0x47d:
            tid = db[0x47d:0x47d + 32].split(b"\x00")[0]
            print(f"  dest+0x47d taskid={tid!r}")
        chunk = db[0x5a:0x5a + 64]
        print(f"  dest+0x5a chunk[:64]={chunk!r}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("address", help="constructor entry VA (e.g. 0x4201a0ee)")
    p.add_argument("--source-size", type=lambda s: int(s, 0), default=0x500)
    p.add_argument("--dest-sp", type=lambda s: int(s, 0), default=8,
                   help="dest struct offset from SP after prologue (fileload: 8)")
    p.add_argument("--dest-size", type=lambda s: int(s, 0), default=0x4b0)
    p.add_argument("--gp", default=hex(GP_VALUE))
    p.add_argument("--max-insns", type=int, default=80_000)
    p.add_argument("--firmware", default="firmware.bin")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--stub-return0", action="append", default=[])
    p.add_argument("--fill-play", action="store_true",
                   help="seed source with play MAC/type/chunk markers")
    p.add_argument("--no-stub-dispatch", action="store_true")
    ns = p.parse_args(argv)

    rep = enumerate_fields(
        int(ns.address, 0),
        source_size=ns.source_size,
        dest_sp=ns.dest_sp,
        dest_size=ns.dest_size,
        gp=int(ns.gp, 0),
        max_insns=ns.max_insns,
        firmware=ns.firmware,
        checkpoint=ns.checkpoint,
        stub_return0=[int(v, 0) for v in ns.stub_return0],
        fill_play=ns.fill_play,
        stub_dispatch=None if ns.no_stub_dispatch else 0x42025eaa,
    )
    print_report(rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
