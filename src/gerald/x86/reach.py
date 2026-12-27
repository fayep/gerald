"""python -m gerald.x86.reach <image> <out prefix> --seeds <file> [--no-data] [--keep-needs] [--allow CHECK=N ...]

What code can run, given code that did. Reads a walk's outputs (<out>.entries .owners .edges .needs) and a seed
list (hex rvas, first field per line: e.g. the entries a runtime saw run), and follows every edge the walk
recorded (call, icall, tail, cond-tail, tail-ptr, tail-indirect, lea, sweep, and relocated pointers) to the
closure. Writes:

  <out>.reach         "function via kind site" per reachable function: the edge that first brought it in
                      (kind "seed" for a function holding a seed; "data" for a pointer to it in a data section,
                      site = the slot), so any surprise traces back to its cause
  <out>.reach.checks  every address that did not map cleanly, counted by class (see CHECKS)

Functions are the walk's (.entries reason "function"), not .pdata's: leaf code without unwind data is a
function too. A site or seed maps to the function holding it through the nearest walked entry at or below it.
Functions with a block that needs AVX-512/XOP are left out (a CPU without them never runs that code) unless
--keep-needs. A data pointer (a relocated slot outside the executable sections: vtables, pointer tables) makes
its target reachable unless --no-data.

Exit status 2 when a check's count exceeds its --allow limit (default 0 for each), so a mapping hole stops a
pipeline instead of showing up later as a missing translation.
"""
from __future__ import annotations

import argparse, bisect, collections, json, sys
from collections import deque

CHECKS = {
    "seed-not-entry": "a seed that is not a walked entry (mapped to the function holding it)",
    "seed-unowned": "a seed below every walked entry (dropped)",
    "edge-target-not-entry": "an edge whose target the walk never reached as an entry (dropped)",
    "sweep-target-not-entry": "a call the gap sweep decoded to an address no walk reached (the sweep reads "
                              "unwalked bytes linearly, so data can decode as a call; dropped)",
    "edge-target-mid-function": "an edge to a walked entry that is not a function start (its function kept)",
    "site-unowned": "an edge site below every walked entry (dropped)",
}


class Graph:
    def __init__(self, prefix: str, is_code=None):
        """prefix: a walk's <out>. is_code(rva) -> bool tells data relocs from code ones (a PE's is_code)."""
        self.entries: dict[int, str] = {}
        for l in open(f"{prefix}.entries"):
            f = l.split()
            self.entries[int(f[0], 16)] = f[1]
        self.functions = {a for a, k in self.entries.items() if k == "function"}
        self.owner: dict[int, int] = {}
        for l in open(f"{prefix}.owners"):
            a, o = l.split()
            self.owner[int(a, 16)] = int(o, 16)
        self._keys = sorted(self.owner)
        self.needs = set()
        try:
            for l in open(f"{prefix}.needs"):
                self.needs.add(int(l.split()[0], 16))
        except FileNotFoundError:
            pass
        self.edges: list[tuple[int, str, int]] = []
        for l in open(f"{prefix}.edges"):
            s, k, t = l.split()
            self.edges.append((int(s, 16), k, int(t, 16)))
        self.is_code = is_code or (lambda rva: True)
        self.checks = collections.Counter()

    def function_of(self, rva: int) -> int | None:
        """The function holding rva: the owner of the nearest walked entry at or below it."""
        i = bisect.bisect_right(self._keys, rva) - 1
        return self.owner[self._keys[i]] if i >= 0 else None

    def target_function(self, t: int, kind: str = "") -> int | None:
        if t in self.functions:
            return t
        if t not in self.entries:
            self.checks["sweep-target-not-entry" if kind == "sweep" else "edge-target-not-entry"] += 1
            return None
        self.checks["edge-target-mid-function"] += 1
        return self.function_of(t)

    def reach(self, seeds, data: bool = True, keep_needs: bool = False) -> dict[int, tuple[int | None, str]]:
        """{function: (site, kind)}: every function reachable from the seeds, with the edge that brought it in."""
        excluded = set() if keep_needs else {f for a in self.needs if (f := self.function_of(a)) is not None}
        out: dict[int, tuple[int | None, str]] = {}
        succ = collections.defaultdict(list)
        roots: list[tuple[int, int | None, str]] = []
        for s, k, t in self.edges:
            tf = self.target_function(t, k)
            if tf is None:
                continue
            if k == "reloc" and not self.is_code(s):
                if data:
                    roots.append((tf, s, "data"))
                continue
            sf = self.function_of(s)
            if sf is None:
                self.checks["site-unowned"] += 1
                continue
            succ[sf].append((tf, s, k))
        for a in seeds:
            if a not in self.entries:
                self.checks["seed-not-entry"] += 1
            f = self.function_of(a)
            if f is None:
                self.checks["seed-unowned"] += 1
                continue
            roots.append((f, a, "seed"))
        q = deque()
        for f, s, k in roots:
            if f not in out and f not in excluded:
                out[f] = (s, k)
                q.append(f)
        while q:
            for t, s, k in succ.get(q.popleft(), ()):
                if t not in out and t not in excluded:
                    out[t] = (s, k)
                    q.append(t)
        return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--no-data", action="store_true", help="don't treat pointers in data sections as reachable")
    ap.add_argument("--keep-needs", action="store_true", help="keep functions with AVX-512/XOP blocks")
    ap.add_argument("--allow", action="append", default=[], metavar="CHECK=N",
                    help=f"tolerate up to N of a check ({', '.join(CHECKS)})")
    a = ap.parse_args(argv)
    from gerald.x86 import pe as pe_mod
    p = pe_mod.load(a.image)
    g = Graph(a.out, p.is_code)
    seeds = [int(l.split()[0], 16) for l in open(a.seeds) if l.strip()]
    r = g.reach(seeds, data=not a.no_data, keep_needs=a.keep_needs)
    with open(a.out + ".reach", "w") as f:
        for fn in sorted(r):
            s, k = r[fn]
            f.write(f"{fn:#x} {'-' if s is None else f'{s:#x}'} {k}\n")
    allow = {}
    for x in a.allow:
        k, n = x.split("=")
        if k not in CHECKS:
            ap.error(f"unknown check {k}")
        allow[k] = int(n)
    report = {"functions": len(g.functions), "reachable": len(r), "seeds": len(seeds),
              "by_kind": dict(collections.Counter(k for _, k in r.values()).most_common()),
              "checks": {k: g.checks.get(k, 0) for k in CHECKS}}
    json.dump(report, open(a.out + ".reach.checks", "w"), indent=1)
    print(json.dumps(report, indent=1))
    over = [k for k in CHECKS if g.checks.get(k, 0) > allow.get(k, 0)]
    if over:
        for k in over:
            print(f"gerald-x86-reach: {k}: {g.checks[k]} > {allow.get(k, 0)} ({CHECKS[k]})", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
