"""Parse a build_capture_patch.py Stage-2 UART report back into a
checkpoint.py-schema device_snapshot checkpoint.

The InkJoy-side capture cave (InkJoy/build_capture_patch.py) hex-encodes
its RTC-relayed payload into `CAP off=<N> hex=<hex>` lines and reports
them one CHUNK_SIZE-byte chunk at a time via the real, proven
esp_log_write() call, tagged with the real boot-relative timestamp that
call already carries -- see that module's docstring for why raw binary
can't go through esp_log_write's `%s` convention directly (an embedded
NUL, a very real value, would truncate the line).

The RTC layout is fixed at CaptureSpec-generation time, not at parse
time: the same CaptureSpec JSON that drove the cave generator is also
the schema this parser needs to slice the reassembled bytes back into
named registers and memory ranges -- so parsing always takes both the
raw UART text AND the originating CaptureSpec dict.

Trust is earned, not assumed. Two checks exist specifically because a
report that merely LENGTH-matches is not the same as one that's actually
intact: (1) the magic word (build_capture_patch.py's CAPTURE_MAGIC,
written by the cave as its own commit marker) must match exactly, not
just get echoed into a note nobody checks; (2) chunks are grouped by the
real timestamp each esp_log_write call carries, and reassembly refuses to
splice chunks from two different capture cycles together even when their
offsets would otherwise look contiguous -- two real captures of the same
entry point share the same magic/entry_va (those are spec constants, not
per-cycle nonces), so magic/entry_va agreement alone cannot catch an
interleaved-cycle Frankenstein payload; only the timestamp can.
"""
from __future__ import annotations

import re
from pathlib import Path

# Must match build_capture_patch.py's CAPTURE_MAGIC exactly -- this is a
# real gate, not decoration: a wrong/corrupt payload that happens to be
# the right length and to carry the right entry_va must still be
# rejected here rather than silently becoming trust=high.
EXPECTED_MAGIC = 0x43415054  # "CAPT"

_LINE_RE = re.compile(
    r"I \((?P<ts>\d+)\) [^:]+: CAP off=(?P<off>\d+) hex=(?P<hex>[0-9a-fA-F]+)"
)


def _parse_int(x) -> int:
    return int(x, 0) if isinstance(x, str) else int(x)


def extract_cycles(text: str) -> dict[int, dict[int, bytes]]:
    """Pull every `CAP off=N hex=...` line into {timestamp: {offset:
    bytes}}, grouped by the real esp_log_write timestamp each line
    carries -- the only signal that can distinguish two genuine capture
    cycles of the SAME entry point (same magic, same entry_va, since
    those are spec constants) from one contiguous cycle."""
    cycles: dict[int, dict[int, bytes]] = {}
    for m in _LINE_RE.finditer(text):
        ts = int(m.group("ts"))
        off = int(m.group("off"))
        cycles.setdefault(ts, {})[off] = bytes.fromhex(m.group("hex"))
    return cycles


def select_cycle(cycles: dict[int, dict[int, bytes]], expected_len: int) -> dict[int, bytes]:
    """Pick exactly one capture cycle's chunks. If more than one
    timestamp is present, prefer the most recent COMPLETE one (starts at
    offset 0, contiguous, reassembles to expected_len) over silently
    merging chunks across cycles."""
    if not cycles:
        raise ValueError("no CAP off=.../hex=... lines found in report text")
    for ts in sorted(cycles, reverse=True):
        chunks = cycles[ts]
        try:
            _reassemble_ordered(chunks, expected_len)
        except ValueError:
            continue
        return chunks
    raise ValueError(
        f"found {len(cycles)} capture cycle(s) (timestamps "
        f"{sorted(cycles)}) but none reassembles to a complete, "
        f"contiguous {expected_len}-byte payload on its own -- refusing "
        f"to splice chunks across different cycles"
    )


def _reassemble_ordered(chunks: dict[int, bytes], expected_len: int) -> bytes:
    ordered = sorted(chunks.items())
    out = bytearray()
    expected_off = 0
    for off, data in ordered:
        if off != expected_off:
            raise ValueError(
                f"gap or overlap in captured chunks: expected next chunk at "
                f"offset {expected_off}, got one at {off} "
                f"(missing/duplicate UART line? incomplete capture?)"
            )
        out += data
        expected_off += len(data)
    if len(out) != expected_len:
        raise ValueError(
            f"reassembled {len(out)} bytes, spec/manifest expects {expected_len} "
            f"-- incomplete report (dropped UART line?) or wrong spec"
        )
    return bytes(out)


def extract_chunks(text: str) -> dict[int, bytes]:
    """Back-compat single-cycle view: use when the caller already knows
    the text contains exactly one capture cycle. Prefer
    reassemble_payload() (which goes through extract_cycles/select_cycle)
    for real report text that might contain more than one."""
    chunks: dict[int, bytes] = {}
    for cycle in extract_cycles(text).values():
        chunks.update(cycle)
    return chunks


def reassemble_payload(text: str, expected_len: int) -> bytes:
    cycles = extract_cycles(text)
    chunks = select_cycle(cycles, expected_len)
    return _reassemble_ordered(chunks, expected_len)


def parse_capture_report(
    text: str,
    spec: dict,
    *,
    device: str | None = None,
    as_of: str | None = None,
    source_checkpoint: dict | None = None,
) -> dict:
    """Reconstruct a checkpoint.py-schema dict with
    provenance.source='device_snapshot' from Stage 2's UART report text
    and the CaptureSpec that generated the cave which produced it.

    `source_checkpoint`, if given, is the ORIGINAL checkpoint dict that
    was used to generate `spec` (via CaptureSpec.from_strace_run). Its
    `stubs`/`stub_return0` are carried forward into the output: which
    validator/gate/RTOS calls need skipping to make forward progress is a
    property of the SCENE, not something the capture itself observes, so
    a device_snapshot checkpoint with no stub list would just regress
    relative to the synthetic one for reasons that have nothing to do
    with the capture being real."""
    reg_names = [str(r).lower() for r in spec.get("regs", [])]
    mem_ranges = [
        (_parse_int(m["addr"]), _parse_int(m["size"])) for m in spec.get("memory", [])
    ]
    entry_va = _parse_int(spec["entry_va"])
    total_len = 8 + 4 * len(reg_names) + sum(size for _, size in mem_ranges)

    payload = reassemble_payload(text, total_len)

    magic = int.from_bytes(payload[0:4], "little")
    if magic != EXPECTED_MAGIC:
        raise ValueError(
            f"magic mismatch: report carries 0x{magic:x}, expected "
            f"0x{EXPECTED_MAGIC:x} -- corrupt/garbage payload must not "
            f"become a trusted checkpoint just because its length and "
            f"entry_va happen to line up"
        )
    got_entry_va = int.from_bytes(payload[4:8], "little")
    if got_entry_va != entry_va:
        raise ValueError(
            f"entry_va mismatch: report carries 0x{got_entry_va:x}, "
            f"spec is for 0x{entry_va:x} -- wrong spec for this report?"
        )

    off = 8
    regs: dict[str, str] = {}
    for name in reg_names:
        val = int.from_bytes(payload[off:off + 4], "little")
        regs[name] = hex(val)
        off += 4

    memory = []
    for addr, size in mem_ranges:
        data = payload[off:off + size]
        memory.append({"addr": hex(addr), "data_hex": data.hex()})
        off += size
    if off != total_len:
        raise ValueError(f"layout mismatch: consumed {off} bytes, expected {total_len}")

    gaps = spec.get("coverage_gaps") or []
    gap_note = ""
    if gaps:
        kinds: dict[str, int] = {}
        for g in gaps:
            kinds[g.get("kind", "?")] = kinds.get(g.get("kind", "?"), 0) + 1
        gap_summary = ", ".join(f"{k}x{n}" for k, n in sorted(kinds.items()))
        gap_note = (
            f" -- INCOMPLETE: {len(gaps)} coverage gap(s) not captured "
            f"({gap_summary}); trust=high covers only the bytes actually "
            f"dumped, not what's stubbed/fictional in the path"
        )

    provenance = {
        "source": "device_snapshot",
        "note": f"captured via RTC-relay cave at entry 0x{entry_va:x} "
                f"(magic 0x{magic:x}){gap_note}",
    }
    if device:
        provenance["device"] = device
    if as_of:
        provenance["as_of"] = as_of

    checkpoint: dict = {
        "provenance": provenance,
        "regs": regs,
        "memory": memory,
        "known": list(regs.keys()),
    }

    if source_checkpoint:
        stubs = source_checkpoint.get("stubs")
        stub_return0 = source_checkpoint.get("stub_return0")
        if stubs:
            checkpoint["stubs"] = stubs
        if stub_return0:
            checkpoint["stub_return0"] = stub_return0
        if stubs or stub_return0:
            provenance["note"] += (
                " -- stubs carried forward from the synthetic scene that "
                "generated this capture's spec, not device-verified"
            )

    # coverage_gaps aren't part of checkpoint.py's schema -- load_checkpoint()
    # ignores unknown top-level keys, so this rides along as a visible,
    # non-breaking record of what this device_snapshot still doesn't know,
    # rather than silently dropping it.
    if gaps:
        checkpoint["_coverage_gaps"] = gaps
    return checkpoint


def parse_capture_report_file(
    path: str, spec_path: str, *, source_checkpoint_path: str | None = None, **kwargs
) -> dict:
    import json

    text = Path(path).read_text(errors="replace")
    spec = json.loads(Path(spec_path).read_text())
    source_checkpoint = None
    if source_checkpoint_path:
        source_checkpoint = json.loads(Path(source_checkpoint_path).read_text())
    return parse_capture_report(text, spec, source_checkpoint=source_checkpoint, **kwargs)


if __name__ == "__main__":
    import argparse
    import json

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log", help="path to a serial_log.py capture (or any text containing CAP off=.../hex=... lines)")
    p.add_argument("spec", help="path to the CaptureSpec JSON that generated the capture cave")
    p.add_argument("--source-checkpoint", default=None,
                   help="original checkpoint used to generate the spec, for carrying stubs/stub_return0 forward")
    p.add_argument("--device", default=None)
    p.add_argument("--as-of", default=None)
    p.add_argument("--output", default=None)
    ns = p.parse_args()

    ckpt = parse_capture_report_file(
        ns.log, ns.spec, source_checkpoint_path=ns.source_checkpoint,
        device=ns.device, as_of=ns.as_of,
    )
    out = json.dumps(ckpt, indent=2)
    if ns.output:
        Path(ns.output).write_text(out)
    else:
        print(out)
