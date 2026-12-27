"""gerald.x86.reach: from code that ran, every function the walk's edges lead to, with the edge that brought it
in, and every address that doesn't map cleanly counted (a hole stops a pipeline instead of becoming a miss)."""
from __future__ import annotations

from gerald.x86.reach import Graph


def _write(tmp_path, entries, owners, edges, needs=()):
    p = str(tmp_path / "t")
    open(p + ".entries", "w").write("".join(f"{a:#x} {k}\n" for a, k in entries.items()))
    open(p + ".owners", "w").write("".join(f"{a:#x} {o:#x}\n" for a, o in owners.items()))
    open(p + ".edges", "w").write("".join(f"{s:#x} {k} {t:#x}\n" for s, k, t in edges))
    open(p + ".needs", "w").write("".join(f"{a:#x} avx512\n" for a in needs))
    return p


# f1 0x1000 (blocks 0x1000, 0x1008) calls f2, leas f3, tail-jumps to f4; f5 only via a vtable slot in data (0x9000);
# f6 has an AVX-512 block; f7 is reached by nothing
ENT = {0x1000: "function", 0x1008: "fallthrough", 0x1020: "function", 0x1030: "function", 0x1040: "function",
       0x1050: "function", 0x1060: "function", 0x1070: "function"}
OWN = {a: (0x1000 if a == 0x1008 else a) for a in ENT}
EDG = [(0x1004, "call", 0x1020), (0x1001, "lea", 0x1030), (0x100C, "tail", 0x1040), (0x9000, "reloc", 0x1050),
       (0x1022, "call", 0x1060)]
is_code = lambda rva: rva < 0x8000


def test_every_edge_kind_reaches(tmp_path):
    g = Graph(_write(tmp_path, ENT, OWN, EDG), is_code)
    r = g.reach([0x1008])
    assert r[0x1000] == (0x1008, "seed")
    assert r[0x1020][1] == "call" and r[0x1030][1] == "lea" and r[0x1040] == (0x100C, "tail")
    assert r[0x1050] == (0x9000, "data")
    assert 0x1070 not in r


def test_needs_and_no_data(tmp_path):
    g = Graph(_write(tmp_path, ENT, OWN, EDG, needs=[0x1060]), is_code)
    r = g.reach([0x1000], data=False)
    assert 0x1060 not in r and 0x1050 not in r
    assert 0x1060 in g.reach([0x1000], data=False, keep_needs=True)


def test_holes_are_counted(tmp_path):
    edges = EDG + [(0x1004, "call", 0x5000), (0x1004, "call", 0x1008)]   # never walked; mid-function
    g = Graph(_write(tmp_path, ENT, OWN, edges), is_code)
    g.reach([0x1003, 0x10])   # not an entry (mapped to f1); below every entry
    assert g.checks["edge-target-not-entry"] == 1
    assert g.checks["edge-target-mid-function"] == 1
    assert g.checks["seed-not-entry"] == 2 and g.checks["seed-unowned"] == 1


def test_speculative_sweep_target_is_its_own_check(tmp_path):
    g = Graph(_write(tmp_path, ENT, OWN, EDG + [(0x1004, "sweep", 0x5001)]), is_code)
    g.reach([0x1000])
    assert g.checks["sweep-target-not-entry"] == 1 and g.checks["edge-target-not-entry"] == 0
