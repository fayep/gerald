"""python -m gerald.x86 <image.exe|dll> <out prefix> [--max-functions N]

Walks an x86-64 PE and writes:
  <out>.entries   one "rva reason" line per guest block entry (function starts, branch targets,
                  fallthroughs, return sites, switch cases, address-taken code)
  <out>.unresolved  indirect call/jmp sites whose target the walk couldn't determine
  <out>.summary   counts
"""
import argparse, collections, json, sys, time
from gerald.x86 import pe as pe_mod, walk

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("out")
ap.add_argument("--max-functions", type=int)
ap.add_argument("--max-insns", type=int, default=200_000)
a = ap.parse_args()
t0 = time.time()
p = pe_mod.load(a.image)
r = walk.build(p, max_functions=a.max_functions, max_insns=a.max_insns)
with open(a.out + ".entries", "w") as f:
    for rva in sorted(r.entries):
        f.write(f"{rva:#x} {r.entries[rva]}\n")
with open(a.out + ".unresolved", "w") as f:
    for rva in sorted(r.unresolved):
        f.write(f"{rva:#x} {r.unresolved[rva]}\n")
summary = {
    "image": a.image, "seconds": round(time.time() - t0), "functions": len(r.functions),
    "entries": len(r.entries), "insns": r.insns,
    "by_reason": dict(collections.Counter(r.entries.values()).most_common()),
    "switches": len(r.switches), "switch_cases": sum(r.switches.values()),
    "unresolved": len(r.unresolved),
    "faults": dict(sorted(r.faults.items(), key=lambda x: -x[1])[:20]),
}
json.dump(summary, open(a.out + ".summary", "w"), indent=1)
print(json.dumps(summary, indent=1))
