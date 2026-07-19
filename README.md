# Gerald

Named after [Gerald of Wales](https://en.wikipedia.org/wiki/Gerald_of_Wales)
(Giraldus Cambrensis, c. 1146–1223) — a traveler and chronicler who wrote
topographies and itineraries of the places he actually went. He did not
draw maps from rumor alone; he walked the ground, then described what he
found.

This Gerald does the same thing to opaque firmware.

## The problem

A binary image is a territory. Static disassembly shows the roads that
exist on paper. It does not tell you which ones are taken, what sits
behind a data-dependent branch, or how a struct is laid out when the
only evidence is the code that builds and consumes it.

Cold starts make that worse: unknown register values, empty RAM, and
indirect calls mean a single concrete run samples one thin path through
a much larger space of behaviors. You can stare at a listing for a long
time and still not know whether you have mapped the function or only
one weather report from inside it.

## What Gerald does

**Mapmaking first.** Gerald explores the *probability space* of the
program: it walks reachable code under a CPU emulator, forces both arms
of uncertain branches, queues deferred paths, and records what it can
prove about control flow and calls. Discoveries persist in a registry so
names and labels survive across sessions — the map accumulates instead
of resetting every run.

**Analysis on top of the map.** Once you have itineraries — named
functions, loop back-edges, known call sites — you can do deep dives
that would be nonsense against a blank image: call traces with typed
arguments, constructor-driven field enumeration (memory shape),
checkpoints that stage realistic register and memory state (with
explicit provenance so a synthetic scene is never mistaken for a device
capture).

The split matters. Exploration builds the atlas. Analysis uses the atlas
to answer specific questions without pretending a single forced path is
the whole country.

## How to think about a session

1. **Enter somewhere real** — a reset vector, a task entry, a handler
   you already suspect.
2. **Let the roadmap walk** — exhaust one function at a time; follow
   callees; keep both sides of unknown branches on the worklist.
3. **Read the listing** — labels, names, and comments are the itinerary,
   not the destination.
4. **Dive** — checkpoint a call site, stub the noise, trace or enumerate
   fields where the map says the interesting structure lives.

## Setup

```bash
uv sync
# Optional: path to a matching vendor SDK tree for ROM symbol enrichment
export ESP_IDF_PATH=/path/to/idf
```

## Usage

```bash
# Explore: worklist-driven map from an entry VA
uv run gerald roadmap 0x408002be --firmware firmware.bin --max-functions 40

# Analyze: signature-aware call trace from a mapped entry
uv run gerald strace 0x4213d136 --firmware firmware.bin \
  --checkpoint examples/some_checkpoint.json

# Analyze: watch a constructor copy fields from a source buffer
uv run gerald fields 0x4201a0ee --fill-play

# Supporting: ROM lookup, recursive-descent CFG
uv run gerald rom 0x40000018
uv run gerald cfg --firmware firmware.bin --function 0x4200cffe
```

Registry file defaults to `./gerald_registry.json` (override with
`GERALD_REGISTRY=` or roadmap’s `--registry`). Checkpoints should declare
`provenance.source` (`synthetic`, `hand_reconstructed`, `derived`,
`device_snapshot`) so trust level stays visible in the trace banner.

## Tests

```bash
uv run pytest
```

## Layout

| Area | Role |
|------|------|
| `roadmap` | Probability-space explorer (one function fully walked at a time) |
| `loop_guard` / `branch_explore` | Branch and call classification for the walk |
| `registry` | Persistent names for functions, globals, heap/stack objects, labels |
| `cave` | Emulator harness over the loaded image segments |
| `strace` / `fields` / `checkpoint` | Deep analysis atop a map + staged state |
| `stdlib` / `heap` / `rom_*` | Enough runtime fiction for traces to stay honest |
| `cfg` | Recursive-descent control-flow graph |
| `targets/` | Per-blob constants — not core mapmaking |

## Status

Early. The core is meant to map any similar RISC-V firmware blob; target
modules hold the particulars of one image at a time.

## License

MIT — see [LICENSE](LICENSE).
