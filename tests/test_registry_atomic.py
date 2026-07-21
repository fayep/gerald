"""Registry saves must be atomic and clean up stale temps."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from gerald.registry import StructRegistry


def test_save_is_atomic_replace(tmp_path: Path):
    path = tmp_path / "gerald_registry.json"
    reg = StructRegistry(path)
    name = reg.name_func(0x42001000, note="probe")
    assert path.exists()
    data = json.loads(path.read_text())
    assert data["func"]["0x42001000"]["name"] == name
    # No leftover temps after a successful save.
    assert not (tmp_path / "gerald_registry.json.tmp").exists()
    assert list(tmp_path.glob(".gerald_registry.json.*.tmp")) == []
    assert reg.path.is_absolute()


def test_cleanup_stale_temps_on_load(tmp_path: Path):
    path = tmp_path / "gerald_registry.json"
    path.write_text(json.dumps({
        "counters": {"bss": 0, "heap": 0, "stack": 0, "func": 0, "label": 0},
        "bss": {}, "heap": {}, "stack": {}, "func": {}, "label": {},
    }))
    orphan = tmp_path / "gerald_registry.json.tmp"
    orphan.write_text("{incomplete")
    legacy = tmp_path / ".gerald_registry.json.deadbeef.tmp"
    legacy.write_text("{incomplete")
    assert orphan.exists() and legacy.exists()

    reg = StructRegistry(path)
    assert not orphan.exists()
    assert not legacy.exists()
    removed = reg.cleanup_stale_temps()
    assert removed == []


def test_cleanup_skips_fresh_temps_when_aged(tmp_path: Path):
    path = tmp_path / "gerald_registry.json"
    reg = StructRegistry(path)
    fresh = tmp_path / "gerald_registry.json.tmp"
    fresh.write_text("{partial")
    assert reg.cleanup_stale_temps(min_age_s=60.0) == []
    assert fresh.exists()
    assert fresh in reg.cleanup_stale_temps(min_age_s=0)
    assert not fresh.exists()


def test_interrupted_save_temp_removed_on_error(tmp_path: Path, monkeypatch):
    path = tmp_path / "gerald_registry.json"
    reg = StructRegistry(path)

    def boom(src, dst):
        raise RuntimeError("simulated crash before replace")

    monkeypatch.setattr("os.replace", boom)
    with pytest.raises(RuntimeError):
        reg.name_bss(0x40820000, "b", note="x")
    # Temp from the failed save must not linger.
    assert not (tmp_path / "gerald_registry.json.tmp").exists()


def test_replace_filenotfound_falls_back_to_direct_write(tmp_path: Path, monkeypatch):
    path = tmp_path / "gerald_registry.json"
    reg = StructRegistry(path)

    def eat_temp(src, dst):
        Path(src).unlink(missing_ok=True)
        raise FileNotFoundError(src)

    monkeypatch.setattr("os.replace", eat_temp)
    name = reg.name_func(0x42001000, note="probe")
    data = json.loads(path.read_text())
    assert data["func"]["0x42001000"]["name"] == name


def test_deferred_saves_flush_once(tmp_path: Path, monkeypatch):
    path = tmp_path / "gerald_registry.json"
    reg = StructRegistry(path)
    writes = {"n": 0}
    real = reg._write_atomic

    def counted():
        writes["n"] += 1
        real()

    monkeypatch.setattr(reg, "_write_atomic", counted)
    with reg.deferred_saves():
        reg.name_func(0x42001000, note="a")
        reg.name_label(0x42001010, note="b")
        reg.name_label(0x42001020, note="c")
        assert writes["n"] == 0
    assert writes["n"] == 1
    data = json.loads(path.read_text())
    assert "0x42001000" in data["func"]
    assert "0x42001010" in data["label"]
