"""Stage 5: UART report text -> device_snapshot checkpoint round-trip.

Uses the exact esp_log_write line shape produced by InkJoy's
build_capture_patch.py (verified against real emulation runs there:
`I (<timestamp>) IJ_CAP: CAP off=<N> hex=<hex>` inside ANSI color codes)
so this fixture matches what a real capture actually looks like, not a
guessed format.
"""
from __future__ import annotations

import json

import pytest

from gerald.capture_parse import (
    EXPECTED_MAGIC,
    _reassemble_ordered,
    extract_cycles,
    parse_capture_report,
    reassemble_payload,
    select_cycle,
)
from gerald.checkpoint import load_checkpoint

SPEC = {
    "entry_va": "0x42025eaa",
    "regs": ["a0", "sp", "gp"],
    "memory": [
        {"addr": "0x40828a50", "size": "0x8"},
        {"addr": "0x40828ab8", "size": "0x8"},
    ],
    "coverage_gaps": [
        {"kind": "heap", "reason": "allocator stubbed; device pointer/contents unknown",
         "context": "callsite=0x408141ae size=0x54"},
    ],
}

# 8 (magic+entry_va) + 3*4 (regs) + 8 + 8 (memory) = 36 bytes, matching
# build_capture_patch.py's own _payload_layout for this spec.
PAYLOAD = (
    EXPECTED_MAGIC.to_bytes(4, "little")
    + 0x42025eaa.to_bytes(4, "little")           # entry_va
    + 0x11111111.to_bytes(4, "little")           # a0
    + 0x22222222.to_bytes(4, "little")           # sp
    + 0x33333333.to_bytes(4, "little")           # gp
    + bytes(range(0x00, 0x08))                    # mem range 1 (8 bytes)
    + bytes(range(0x10, 0x18))                    # mem range 2 (8 bytes)
)
assert len(PAYLOAD) == 36
assert int.from_bytes(PAYLOAD[0:4], "little") == EXPECTED_MAGIC


def _uart_lines(payload: bytes, ts: int, tag: str = "IJ_CAP") -> str:
    return "\n".join(
        f"\x1b[0;32mI ({ts}) {tag}: CAP off={off} hex={payload[off:off + 16].hex()}\x1b[0m"
        for off in range(0, len(payload), 16)
    )


UART_TEXT = _uart_lines(PAYLOAD, ts=1000) + "\nI (1000) IJ_MAIN: some unrelated boot line\n"


def test_extract_cycles_groups_by_timestamp():
    cycles = extract_cycles(UART_TEXT)
    assert list(cycles) == [1000]
    assert sorted(cycles[1000]) == [0, 16, 32]
    assert cycles[1000][0] == PAYLOAD[0:16]


def test_reassemble_detects_gap():
    with pytest.raises(ValueError, match="gap or overlap"):
        _reassemble_ordered({0: PAYLOAD[0:16], 32: PAYLOAD[32:36]}, len(PAYLOAD))


def test_reassemble_refuses_to_splice_two_cycles():
    # Two genuinely different capture cycles of the SAME entry point share
    # the same magic/entry_va (spec constants, not per-cycle nonces) --
    # only the timestamp distinguishes them. Neither cycle here is
    # individually complete, so this must be rejected outright rather than
    # silently merged into a payload that still length-checks.
    text = (
        _uart_lines(PAYLOAD, ts=1000).split("\n")[0] + "\n"  # only off=0 from cycle 1000
        + "\n".join(_uart_lines(PAYLOAD, ts=2000).split("\n")[1:])  # off=16,32 from cycle 2000
    )
    with pytest.raises(ValueError, match="none reassembles to a complete"):
        reassemble_payload(text, len(PAYLOAD))


def test_reassemble_prefers_latest_complete_cycle():
    # An earlier complete cycle followed by a second, separate complete
    # cycle (e.g. two real captures back to back) -- the most recent
    # complete cycle wins, not a length-matching splice of both.
    other_payload = bytearray(PAYLOAD)
    other_payload[8:12] = (0x99999999).to_bytes(4, "little")  # different a0
    text = _uart_lines(PAYLOAD, ts=1000) + "\n" + _uart_lines(bytes(other_payload), ts=2000)
    got = reassemble_payload(text, len(PAYLOAD))
    assert got == bytes(other_payload)


def test_parse_capture_report_round_trip():
    ckpt = parse_capture_report(UART_TEXT, SPEC, device="ij_epd-D0CF13EF4080")

    assert ckpt["provenance"]["source"] == "device_snapshot"
    assert ckpt["provenance"]["device"] == "ij_epd-D0CF13EF4080"
    assert "1 coverage gap(s)" in ckpt["provenance"]["note"]
    assert ckpt["regs"] == {"a0": hex(0x11111111), "sp": hex(0x22222222), "gp": hex(0x33333333)}
    assert ckpt["memory"] == [
        {"addr": hex(0x40828a50), "data_hex": "0001020304050607"},
        {"addr": hex(0x40828ab8), "data_hex": "1011121314151617"},
    ]
    assert ckpt["_coverage_gaps"] == SPEC["coverage_gaps"]

    # load_checkpoint() must accept this as a normal checkpoint -- unknown
    # top-level keys (here, _coverage_gaps) are ignored, not rejected.
    normalized = load_checkpoint_from_dict(ckpt)
    assert normalized["provenance"]["source"] == "device_snapshot"
    assert normalized["provenance"]["trust"] == "high"
    assert normalized["regs"]["a0"] == 0x11111111


def test_wrong_entry_va_rejected():
    other_spec = dict(SPEC, entry_va="0xdeadbeef")
    with pytest.raises(ValueError, match="entry_va mismatch"):
        parse_capture_report(UART_TEXT, other_spec)


def test_wrong_magic_rejected_even_with_matching_length_and_entry_va():
    corrupt = bytearray(PAYLOAD)
    corrupt[0:4] = (0xDEADBEEF).to_bytes(4, "little")  # wrong magic, everything else intact
    text = _uart_lines(bytes(corrupt), ts=1000)
    with pytest.raises(ValueError, match="magic mismatch"):
        parse_capture_report(text, SPEC)


def test_stubs_carried_forward_from_source_checkpoint():
    source_checkpoint = {
        "stubs": [{"addr": "0x4201c7b8", "return": 0}],
        "stub_return0": ["0x42025d08"],
    }
    ckpt = parse_capture_report(UART_TEXT, SPEC, source_checkpoint=source_checkpoint)
    assert ckpt["stubs"] == source_checkpoint["stubs"]
    assert ckpt["stub_return0"] == source_checkpoint["stub_return0"]
    assert "carried forward from the synthetic scene" in ckpt["provenance"]["note"]

    # and it must still actually load as a checkpoint with those stubs intact
    # (load_checkpoint folds stub_return0 into the same normalized list)
    normalized = load_checkpoint_from_dict(ckpt)
    assert (0x4201c7b8, 0) in normalized["stubs"]
    assert (0x42025d08, 0) in normalized["stubs"]


def load_checkpoint_from_dict(ckpt: dict):
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(ckpt, f)
        path = f.name
    return load_checkpoint(path)
