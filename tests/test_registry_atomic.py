"""Registry saves must be atomic and clean up stale temps."""
from __future__ import annotations

import json
from pathlib import Path

from gerald.registry import StructRegistry


def test_save_is_atomic_replace(tmp_path: Path):
    path = tmp_path / "gerald_registry.json"
    reg = StructRegistry(path)
    name = reg.name_func(0x42001000, note="probe")
    assert path.exists()
    data = json.loads(path.read_text())
    assert data["func"]["0x42001000"]["name"] == name
    # No leftover temps after a successful save.
    assert list(tmp_path.glob(".gerald_registry.json.*.tmp")) == []


def test_cleanup_stale_temps_on_load(tmp_path: Path):
    path = tmp_path / "gerald_registry.json"
    path.write_text(json.dumps({
        "counters": {"bss": 0, "heap": 0, "stack": 0, "func": 0, "label": 0},
        "bss": {}, "heap": {}, "stack": {}, "func": {}, "label": {},
    }))
    orphan = tmp_path / ".gerald_registry.json.deadbeef.tmp"
    orphan.write_text("{incomplete")
    assert orphan.exists()

    reg = StructRegistry(path)
    assert not orphan.exists()
    removed = reg.cleanup_stale_temps()
    assert removed == []


def test_interrupted_save_temp_removed_on_error(tmp_path: Path, monkeypatch):
    path = tmp_path / "gerald_registry.json"
    reg = StructRegistry(path)

    real_replace = __import__("os").replace

    def boom(src, dst):
        raise RuntimeError("simulated crash before replace")

    monkeypatch.setattr("os.replace", boom)
    with __import__("pytest").raises(RuntimeError):
        reg.name_bss(0x40820000, "b", note="x")
    # Temp from the failed save must not linger.
    assert list(tmp_path.glob(".gerald_registry.json.*.tmp")) == []
    monkeypatch.setattr("os.replace", real_replace)
