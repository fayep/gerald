"""Checkpoint provenance must self-document trust level."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from gerald.checkpoint import (
    PROVENANCE_SOURCES,
    format_provenance,
    load_checkpoint,
)


def _write(tmp: Path, obj: dict) -> Path:
    p = tmp / "ck.json"
    p.write_text(json.dumps(obj))
    return p


def test_missing_provenance_is_unknown_low_trust(tmp_path: Path):
    p = _write(tmp_path, {"regs": {"a0": "0x1"}})
    ck = load_checkpoint(p)
    assert ck["provenance"]["source"] == "unknown"
    assert ck["provenance"]["trust"] == "low"


def test_synthetic_is_low_trust(tmp_path: Path):
    p = _write(
        tmp_path,
        {
            "provenance": {
                "source": "synthetic",
                "note": "packed from layout",
            },
            "regs": {"a0": 0},
        },
    )
    ck = load_checkpoint(p)
    assert ck["provenance"]["source"] == "synthetic"
    assert ck["provenance"]["trust"] == "low"
    assert "packed" in ck["provenance"]["note"]


def test_device_snapshot_is_high_trust(tmp_path: Path):
    p = _write(
        tmp_path,
        {"provenance": {"source": "device_snapshot", "device": "unit-under-test"}, "regs": {}},
    )
    ck = load_checkpoint(p)
    assert ck["provenance"]["trust"] == "high"
    assert ck["provenance"]["device"] == "unit-under-test"


def test_string_provenance_shorthand(tmp_path: Path):
    p = _write(tmp_path, {"provenance": "hand_reconstructed", "regs": {}})
    ck = load_checkpoint(p)
    assert ck["provenance"]["source"] == "hand_reconstructed"
    assert ck["provenance"]["trust"] == "medium"


def test_reject_unknown_source(tmp_path: Path):
    p = _write(tmp_path, {"provenance": {"source": "magic"}, "regs": {}})
    with pytest.raises(ValueError, match="provenance.source"):
        load_checkpoint(p)


def test_format_provenance_mentions_trust(tmp_path: Path):
    p = _write(
        tmp_path,
        {"provenance": {"source": "synthetic", "note": "demo"}, "regs": {}},
    )
    line = format_provenance(load_checkpoint(p))
    assert "source=synthetic" in line
    assert "trust=low" in line
    assert "demo" in line


def test_example_fileload_checkpoint_declares_synthetic():
    root = Path(__file__).resolve().parents[1]
    ck = load_checkpoint(root / "examples/fileload_play_checkpoint.json")
    assert ck["provenance"]["source"] == "synthetic"
    assert ck["provenance"]["trust"] == PROVENANCE_SOURCES["synthetic"]
