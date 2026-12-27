"""python -m gerald.x86 <image.exe|dll> <out prefix> [--max-functions N]

Walks an x86-64 PE and writes:
  <out>.entries   one "rva reason" line per guest block entry (function starts, branch targets,
                  fallthroughs, return sites, switch cases, address-taken code)
  <out>.kinds     "rva kind,kind..." for every entry reached for more than one reason (.entries shows the
                  primary one: a kind a dispatcher can land on outranks branch/fallthrough)
  <out>.returns   "return-site call-site how callee [noreturn]" for every call walked (how: call, icall, import,
                  unresolved, or sweep: found by linear decode of code the emulated walk never reached;
                  callee "-" when not in this image)
  <out>.unresolved  indirect call/jmp sites whose target the walk couldn't determine
  <out>.functions "begin end chunks [b-e ...]" per .pdata function: end is the contiguous extent (primary entry
                  plus the chained fragments right after it); the list shows every range when there is more than one
  <out>.owners    "rva owner" per entry: the function whose walk first reached it (reachability grouping, covering
                  leaf code without .pdata too)
  <out>.needs     "rva extension" per entry whose block holds an AVX-512 (EVEX) or XOP instruction: code a program
                  that picks paths by CPUID never runs on a CPU that doesn't report the extension (and a translator
                  without it can't decode); listed so a consumer can leave it out or not count it as missing
  <out>.edges     "site kind target" for every code reference: the walk's call, icall, tail, cond-tail, tail-ptr,
                  tail-indirect, lea and sweep (site = the instruction), and reloc (site = a relocated 8-byte slot,
                  in data or code, that holds the target's address). Map a site to its function with <out>.owners
                  (code) or keep it as a data address (vtables, function-pointer tables)
  <out>.suspect   "entry reason instruction" for entries whose block decodes into an overlap (an instruction that
                  starts inside another decoded one: two alignments of the same bytes) or a bad site (undecodable,
                  or privileged: sti, in, out...): data or a wrong branch target walked as code. Don't trust them
                  inside one translation of their function
  <out>.summary   counts
"""
import argparse, collections, json, os, sys, time
from gerald.x86 import pe as pe_mod, walk

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("out")
ap.add_argument("--max-functions", type=int)
ap.add_argument("--max-insns", type=int, default=200_000)
ap.add_argument("--fexcheck", default="auto",
                help="ask FEX's decoder (native/fexcheck) which instructions it translates: a path, 'auto' (build/"
                     "fexcheck when it and the host features are there) or 'no' (tell extensions by encoding)")
ap.add_argument("--hostfeatures", help="the target's FEX host-feature bits (hex), as FEX_HOSTFEATURES")
ap.add_argument("--seeds", help="file of extra entry rvas (hex, first field per line): any the walk never reaches is "
                "walked as a function, e.g. entries a runtime was seen to use")
ap.add_argument("--check", help="file (or .gz) of more rvas to judge for <out>.suspect like the walk's own entries "
                "(hex, first field per line), without walking them: e.g. a translator's whole entry list")
a = ap.parse_args()
t0 = time.time()
p = pe_mod.load(a.image)
extra = [p.base + int(l.split()[0], 16) for l in open(a.seeds) if l.strip()] if a.seeds else None
tr = None
if a.fexcheck != "no":
    from . import fexcheck
    hf = a.hostfeatures or os.environ.get("FEX_HOSTFEATURES")
    exe = fexcheck.DEFAULT if a.fexcheck == "auto" else a.fexcheck
    if hf and os.access(exe, os.X_OK):
        tr = fexcheck.FexCheck(a.image, hf, exe)
    elif a.fexcheck != "auto":
        sys.exit(f"--fexcheck {a.fexcheck}: needs the binary and --hostfeatures (or FEX_HOSTFEATURES)")
check = ()
if a.check:
    import gzip
    with (gzip.open(a.check, "rt") if a.check.endswith(".gz") else open(a.check)) as f:
        check = [int(l.split()[0], 16) for l in f if l.strip()]
r = walk.build(p, max_functions=a.max_functions, max_insns=a.max_insns, extra_seeds=extra, translator=tr, check=check)
with open(a.out + ".entries", "w") as f:
    for rva in sorted(r.entries):
        f.write(f"{rva:#x} {r.entries[rva]}\n")
with open(a.out + ".kinds", "w") as f:
    for rva in sorted(r.kinds):
        if len(r.kinds[rva]) > 1:
            f.write(f"{rva:#x} {','.join(sorted(r.kinds[rva], key=walk.kind_rank))}\n")
with open(a.out + ".returns", "w") as f:
    for rva in sorted(r.returns):
        site, how, callee, noret = r.returns[rva]
        f.write(f"{rva:#x} {site:#x} {how} {callee:#x}{' noreturn' if noret else ''}\n" if callee is not None
                else f"{rva:#x} {site:#x} {how} -{' noreturn' if noret else ''}\n")
with open(a.out + ".unresolved", "w") as f:
    for rva in sorted(r.unresolved):
        f.write(f"{rva:#x} {r.unresolved[rva]}\n")
with open(a.out + ".owners", "w") as f:
    for rva in sorted(r.owners):
        f.write(f"{rva:#x} {r.owners[rva]:#x}\n")
with open(a.out + ".needs", "w") as f:
    for rva in sorted(r.needs):
        f.write(f"{rva:#x} {r.needs[rva]}\n")
edges = set(r.edges)
for slot in p.relocs:
    if slot + 8 <= p.size:
        t = p.u64(slot) - p.base
        if 0 <= t < p.size and p.is_code(t):
            edges.add((slot, "reloc", t))
with open(a.out + ".edges", "w") as f:
    for site, kind, t in sorted(edges):
        f.write(f"{site:#x} {kind} {t:#x}\n")
with open(a.out + ".suspect", "w") as f:
    for e in sorted(r.suspect):
        why, at = r.suspect[e]
        f.write(f"{e:#x} {why} {at:#x}\n")
with open(a.out + ".functions", "w") as f:
    for b in sorted(p.functions):
        _, end = p.extent(b)
        ch = p.chunks.get(b, [(b, p.functions[b])])
        f.write(f"{b:#x} {end:#x} {len(ch)}" + ("" if len(ch) == 1 else " " + " ".join(f"{x:#x}-{y:#x}" for x, y in ch)) + "\n")
split = sum(1 for b in p.functions if p.extent(b)[1] != p.functions[b])
summary = {
    "image": a.image, "seconds": round(time.time() - t0), "functions": len(r.functions),
    "entries": len(r.entries), "insns": r.insns,
    "by_reason": dict(collections.Counter(r.entries.values()).most_common()),
    "by_kind_all": dict(collections.Counter(k for v in r.kinds.values() for k in v).most_common()),
    "multi_kind": sum(1 for v in r.kinds.values() if len(v) > 1),
    "returns": len(r.returns), "noreturn_calls": sum(1 for v in r.returns.values() if v[3]),
    "switches": len(r.switches), "switch_cases": sum(r.switches.values()),
    "unresolved": len(r.unresolved),
    "translator": r.translator,
    "suspect": dict(collections.Counter(w for w, _ in r.suspect.values()).most_common()),
    "edges": dict(collections.Counter(k for _, k, _ in edges).most_common()),
    "needs": dict(collections.Counter(r.needs.values()).most_common()),
    "split_functions": split, "fragments": len(p.fragments),
    "cold_fragments": sum(1 for b, (e, o) in p.fragments.items() if not (p.extent(o)[0] <= b < p.extent(o)[1])),
    "faults": dict(sorted(r.faults.items(), key=lambda x: -x[1])[:20]),
}
json.dump(summary, open(a.out + ".summary", "w"), indent=1)
print(json.dumps(summary, indent=1))
