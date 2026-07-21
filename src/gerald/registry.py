"""Persistent naming registry for structures AND subroutines discovered
while tracing a firmware blob -- turns "some hex address" into a
stable, readable tag (G1b, S1m, F3, ...) reused across runs and sessions,
instead of re-deriving/renaming the same thing every time it resurfaces.

Naming scheme: prefix (G/H/S/F) + a per-kind sequential counter + a type
code. ANY entry can start with no type suffix -- not just functions.
The type code was never a platonic property something either has or
lacks; it's a description of how the thing has actually been observed to
be used (a `lw` there, a `lbu` here, a call whose return register turned
out to hold a pointer). A freshly-noticed address genuinely might not
have enough evidence yet to say "this is a byte" vs "this is 4 bytes of
something else" -- that's exactly the state functions start in by
default (a call target is easy to locate before anything has confirmed
what it returns), but it can just as easily apply to a bss global or a
stack/heap object the moment you first spot it, before you've traced
what actually touches it. `dtype` is optional everywhere for this
reason; once real evidence exists (an access pattern seen, a return
value observed), call rename(name, dtype=...) to add or change the type
suffix -- untyped is a statement about current evidence, not a
permanent property of the entry.

Type codes (the trailing letter(s) after the counter):
    b       byte / 8-bit
    s       short / 16-bit
    l       long / 32-bit
    ll      64-bit
    string  a NUL-terminated / formatted string value
    m       memory -- a block of memory (malloc'd, calloc'd, or simply
            accessed via an offset from some base) with its own dict of
            sub-fields keyed by offset (`fields`, not freeform `notes` --
            see add_field()). An `m` entry can be EITHER a homogeneous
            array of one type (a single field entry with `count>1`, e.g.
            `b[64]`) OR a struct of independently-typed fields at
            different offsets, OR both at once -- `m` just means "this
            address denotes a region with internal structure," the shape
            of that structure lives in `fields`, not in the type code.

Five kinds, each with a different STABLE key -- the runtime pointer
itself is only stable for three of them:

- bss:   a fixed global's own absolute address (e.g. 0x40826d18) IS
         stable across every run of this firmware, so that's the key.
- func:  a subroutine's own ENTRY address (e.g. 0x4213d136 for fopen) is
         ALSO stable -- real code at a fixed address in the loaded image,
         same as a bss global. Starts with no type code (return type not
         yet confirmed by observation -- see above), upgradeable later.
         This is the kind for "locate this subroutine" / "substitute
         this known address with its name" (stdlib, ROM, task entries,
         anything call-target-shaped).
- label: a specific address worth naming that ISN'T a whole subroutine's
         entry point or a data structure -- a loop back-edge target, a
         branch destination, any "point of interest" found mid-function.
         Also a fixed, stable address, same as bss/func -- just a
         different conceptual role (a location, not a callable thing or
         storage). Keyed the same simple way as bss/func.
- heap:  the runtime pointer returned by an allocator is NOT stable --
         it depends on allocation order/our fake bump-allocator's state,
         which varies run to run. What IS stable is the CALL SITE that
         requests the allocation (e.g. the `jal` address at 0x42025ece)
         -- key on that instead of any pointer value. (Don't confuse
         with `func`: an allocator FUNCTION's own entry belongs under
         `func` -- `heap` is for specific allocated objects.)
- stack: same instability problem as heap (sp-relative, varies with call
         depth/context), same fix -- key on (owning function entry VA,
         base offset from sp), e.g. (0x4201a0ee, 8).

Usage:
    from gerald.registry import registry
    name = registry.name_bss(0x40826d18, "m", note="fileload_task small msg buffer")
    registry.add_field(name, 0x07, "b", note="message type byte")
    registry.add_field(name, 0x28, "s", note="copied into S1m+0x40")

    name = registry.name_func(0x4213d136, note="fopen, hardware-verified")

    name = registry.name_label(0x40814cea, note="FreeRTOS vListInsert-shaped loop back-edge target")

    name = registry.name_stack(0x4201a0ee, 8, "m", note="download-task struct")
    registry.add_field(name, 0x494, "l", note="task-type dispatch field")

    registry.format_addr(0x4213d136)  # -> "F1@0x4213d136" if named, else "0x4213d136"
"""
from __future__ import annotations

import json
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

# Override with GERALD_REGISTRY=/path/to/registry.json
REGISTRY_PATH = Path(os.environ.get("GERALD_REGISTRY", "gerald_registry.json"))

_PREFIX = {"bss": "G", "heap": "H", "stack": "S", "func": "F", "label": "L"}
_KINDS = ("bss", "heap", "stack", "func", "label")
_TYPE_CODES = {"b", "s", "l", "ll", "string", "m"}

# Sentinel for record_observation()/classify_variance(): "a real value
# genuinely couldn't be determined," kept distinct from every real value
# a register/address could actually hold -- crucially including 0 and -1
# (0xffffffff), both of which are legitimate real values seen elsewhere
# in this firmware (e.g. F31l's flag global genuinely IS -1 at cold
# boot). Never conflate "couldn't tell" with any real observed value.
UNKNOWN = "UNKNOWN"


def _resolve_registry_path(path: Path | str) -> Path:
    """Absolute path so saves stay put if cwd changes mid-run."""
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = p.resolve()
    return p


class StructRegistry:
    def __init__(self, path: Path = REGISTRY_PATH):
        self.path = _resolve_registry_path(path)
        self.data = {
            "counters": {k: 0 for k in _KINDS},
            "bss": {}, "heap": {}, "stack": {}, "func": {}, "label": {},
        }
        self._defer_depth = 0
        self._dirty = False
        self._load()

    def _tmp_candidates(self) -> list[Path]:
        """Possible leftover temps next to the registry (current + legacy)."""
        path = self.path
        out = [path.with_name(path.name + ".tmp")]
        out.extend(path.parent.glob(f".{path.name}.*.tmp"))
        # Unique while preserving order.
        seen: set[Path] = set()
        uniq: list[Path] = []
        for p in out:
            if p not in seen:
                seen.add(p)
                uniq.append(p)
        return uniq

    def cleanup_stale_temps(self, *, min_age_s: float = 0.0) -> list[Path]:
        """Remove leftover atomic-write temps from interrupted saves.

        When min_age_s > 0, skip temps newer than that — an in-flight
        save's temp must not be unlinked by a nested load/cleanup.
        """
        now = time.time()
        removed = []
        for p in self._tmp_candidates():
            try:
                if not p.exists():
                    continue
                if min_age_s > 0 and (now - p.stat().st_mtime) < min_age_s:
                    continue
                p.unlink()
                removed.append(p)
            except OSError:
                pass
        return removed

    @contextmanager
    def deferred_saves(self):
        """Coalesce disk writes; flush once when the outermost block exits.

        Roadmap code hooks call name_label/name_func on nearly every
        branch — fsync-per-call is slow and widens the window where an
        external cleaner can delete the live temp between write and
        os.replace.
        """
        self._defer_depth += 1
        try:
            yield self
        finally:
            self._defer_depth -= 1
            if self._defer_depth == 0 and self._dirty:
                self._dirty = False
                self._write_atomic()

    def flush(self) -> None:
        """Force a disk write if deferred mutations are pending."""
        if self._dirty:
            self._dirty = False
            self._write_atomic()

    def _load(self):
        # Orphans from SIGKILL / crash between temp write and os.replace.
        self.cleanup_stale_temps(min_age_s=0)
        if self.path.exists():
            try:
                with open(self.path) as f:
                    loaded = json.load(f)
            except json.JSONDecodeError as e:
                raise json.JSONDecodeError(
                    f"{e.msg} in {self.path} (corrupt/truncated registry? "
                    f"re-run after fixing or deleting it)",
                    e.doc,
                    e.pos,
                ) from e
            for k in _KINDS:
                loaded.setdefault(k, {})
            loaded.setdefault("counters", {})
            for k in _KINDS:
                loaded["counters"].setdefault(k, 0)
            self.data = loaded

    def _save(self):
        if self._defer_depth:
            self._dirty = True
            return
        self._write_atomic()

    def _write_atomic(self):
        # Atomic replace via a fixed sibling temp (`registry.json.tmp`), then
        # os.replace(). Avoid hidden mkstemp names (`.registry.json.XXXX.tmp`):
        # those match gitignore cleaners / IDE sweeps and have been observed
        # to vanish between fsync and replace (FileNotFoundError mid-roadmap).
        path = self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(path.name + ".tmp")
        payload = json.dumps(self.data, indent=2, sort_keys=True)
        try:
            with open(tmp_path, "w") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(str(tmp_path), str(path))
        except FileNotFoundError:
            # Temp was reaped externally; prefer a complete registry over
            # killing a long roadmap session. Direct write can tear on
            # crash, but load() already diagnoses truncated JSON.
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            with open(path, "w") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _name_for_key(self, kind: str, key: str, dtype: str | None, note: str = "") -> str:
        table = self.data[kind]
        if key in table:
            entry = table[key]
        else:
            if dtype is not None and dtype not in _TYPE_CODES:
                raise ValueError(f"unknown type code {dtype!r}, must be one of {_TYPE_CODES}")
            self.data["counters"][kind] += 1
            n = self.data["counters"][kind]
            suffix = "" if dtype is None else dtype
            entry = {"name": f"{_PREFIX[kind]}{n}{suffix}", "type": dtype, "notes": []}
            if dtype == "m":
                entry["fields"] = {}
            table[key] = entry
        if note and note not in entry["notes"]:
            entry["notes"].append(note)
        self._save()
        return entry["name"]

    def name_bss(self, addr: int, dtype: str | None = None, note: str = "") -> str:
        return self._name_for_key("bss", hex(addr), dtype, note)

    def name_func(self, entry_va: int, dtype: str | None = None, note: str = "") -> str:
        return self._name_for_key("func", hex(entry_va), dtype, note)

    def func_vas(self) -> list[int]:
        """All registered function entry VAs, sorted ascending.

        Used to preseed the roadmap worklist so a resumed session can
        interleave across already-mapped regions instead of only BFS-ing
        from one fresh entry."""
        vas: list[int] = []
        for key in self.data.get("func", {}):
            try:
                vas.append(int(key, 16))
            except ValueError:
                continue
        vas.sort()
        return vas

    def name_label(self, addr: int, dtype: str | None = None, note: str = "") -> str:
        return self._name_for_key("label", hex(addr), dtype, note)

    def name_heap(self, callsite_va: int, dtype: str | None = None, note: str = "") -> str:
        return self._name_for_key("heap", hex(callsite_va), dtype, note)

    def record_alloc(self, callsite_va: int, size: int, note: str = "") -> str:
        """The heap-allocator counterpart to add_field(): call this every
        time a real allocation happens (from a stubbed malloc/heap_caps
        call), not just once. Gets-or-creates the H{n}m entry for this
        callsite (evidence that it's a memory block -- same auto-upgrade
        behavior as add_field()), then records the observed size under
        a top-level `_size` list on the entry (not inside `fields`,
        since it's a property of the allocation event itself, not an
        offset within it -- and not a single scalar, since the same
        callsite can legitimately request different sizes across calls;
        `_size` accumulates every distinct size actually observed,
        de-duplicated, so it stays honest about that instead of
        overwriting with whatever the most recent call happened to be)."""
        name = self.name_heap(callsite_va, "m", note=note)
        _, _, entry = self._find_entry(name)
        sizes = entry.setdefault("_size", [])
        if size not in sizes:
            sizes.append(size)
            sizes.sort()
        self._save()
        return name

    def name_stack(self, func_va: int, offset: int, dtype: str | None = None, note: str = "") -> str:
        return self._name_for_key("stack", f"{hex(func_va)}:{hex(offset)}", dtype, note)

    def record_observation(self, name: str, key: str, value: int | None):
        """Record one observed value for `key` (e.g. a register name at
        a specific branch/label, or any other variable-shaped thing
        worth watching over time) under the entry named `name`.

        `value=None` means a real value genuinely couldn't be
        determined at all -- an unreadable register, an unresolvable
        operand -- and is recorded as the literal string `UNKNOWN`,
        NOT silently skipped and NOT conflated with any real value
        (crucially, not 0 and not -1, both of which are legitimate
        real values seen elsewhere in this firmware). "We tried and
        couldn't tell" is a different, still-useful fact from "we never
        looked" (no `_observed` entry at all for that key).

        Values accumulate in a de-duplicated list per key under the
        entry's `_observed` dict, so classify_variance() can later tell
        invariant (always the same real value), variant (differs across
        observations), or unknown (never successfully read) apart --
        that's the whole point of keeping `UNKNOWN` and real values
        distinguishable rather than merged into one bucket."""
        _, _, entry = self._find_entry(name)
        if entry is None:
            raise KeyError(f"no registered entry named {name!r}")
        observed = entry.setdefault("_observed", {})
        values = observed.setdefault(key, [])
        tag = UNKNOWN if value is None else hex(value & 0xFFFFFFFF)
        if tag not in values:
            values.append(tag)
        self._save()

    def classify_variance(self, name: str, key: str) -> str:
        """Human-readable classification of everything observed so far
        for `key` under entry `name`: invariant (one real value, always
        the same), variant (more than one distinct real value seen),
        unknown (only ever recorded as UNKNOWN, never a real value), or
        "no data observed yet" (key never recorded at all -- distinct
        from "unknown", which means we DID look and genuinely
        couldn't tell)."""
        _, _, entry = self._find_entry(name)
        if entry is None or "_observed" not in entry or key not in entry["_observed"]:
            return "no data observed yet"
        values = entry["_observed"][key]
        real_values = [v for v in values if v != UNKNOWN]
        if not real_values:
            return "unknown (never successfully read)"
        if len(real_values) == 1:
            suffix = ", but sometimes unreadable" if UNKNOWN in values else ""
            return f"invariant (always {real_values[0]}{suffix})"
        return f"variant ({', '.join(real_values)})"

    def _find_entry(self, name: str):
        for kind in _KINDS:
            for key, entry in self.data[kind].items():
                if entry["name"] == name:
                    return kind, key, entry
        return None, None, None

    def add_field(self, name: str, offset: int, dtype: str, note: str = "", count: int = 1):
        """Attach a typed sub-field to an entry's own `fields` dict, keyed
        by offset from that entry's base -- the structured alternative to
        a freeform notes string, so field type/offset/size stay
        machine-readable. If the entry doesn't have a confirmed type yet
        (the common case: an address was noticed before anything traced
        what touches it), the first add_field() call establishes it as
        a memory block ('m') -- discovering a sub-field IS the evidence
        that makes it structured memory, not something that needed
        declaring up front. Refuses to silently clobber an entry that was
        already confirmed as a genuinely different, non-memory scalar
        type -- that's a real conflict, not something to paper over."""
        if dtype not in _TYPE_CODES:
            raise ValueError(f"unknown type code {dtype!r}, must be one of {_TYPE_CODES}")
        kind, key, entry = self._find_entry(name)
        if entry is None:
            raise KeyError(f"no registered entry named {name!r}")
        current = entry.get("type")
        if current is None:
            entry["type"] = "m"
            entry.setdefault("fields", {})
        elif current != "m":
            raise ValueError(
                f"{name!r} was already confirmed as type {current!r} (not a memory block) -- "
                f"can't add a sub-field without first resolving that conflict")
        else:
            entry.setdefault("fields", {})
        entry["fields"][hex(offset)] = {"type": dtype, "count": count, "note": note}
        self._save()

    def describe(self, name: str, note: str):
        """Attach an extra top-level note to an already-named entry."""
        _, _, entry = self._find_entry(name)
        if entry is None:
            raise KeyError(f"no registered entry named {name!r}")
        if note not in entry["notes"]:
            entry["notes"].append(note)
            self._save()

    def set_func_alias(self, name: str, alias: str, *, source: str = "logtag") -> bool:
        """Attach a display alias to a func entry (e.g. ESP-IDF log tag).

        Does not rename the stable `F{n}` key. Source priority:
        `rom` > `known` > `logtag`. Stronger sources upgrade weaker ones;
        the first `logtag` wins over later different tags (shared module
        tags like IJ_MAIN are fine — many F-entries may share one alias).

        Returns True if the alias is set (or already equal under a source
        at least as strong).
        """
        kind, _key, entry = self._find_entry(name)
        if entry is None:
            raise KeyError(f"no registered entry named {name!r}")
        if kind != "func":
            raise ValueError(f"{name!r} is kind {kind!r}, not func")
        alias = str(alias).strip()
        if not alias:
            return False
        priority = {"rom": 3, "known": 2, "logtag": 1}
        new_pri = priority.get(source, 0)
        prev = entry.get("alias")
        prev_src = entry.get("alias_source")
        prev_pri = priority.get(prev_src or "", 0)
        if prev and new_pri < prev_pri:
            return False
        if prev and new_pri == prev_pri and prev != alias and source == "logtag":
            return False
        if prev == alias and prev_src == source:
            return True
        entry["alias"] = alias
        entry["alias_source"] = source
        note = f"{source}: {alias}"
        if note not in entry["notes"]:
            entry["notes"].append(note)
        self._save()
        return True

    def get_func_alias(self, entry_va: int) -> str | None:
        """Display alias for a function VA, if one was recorded."""
        entry = self.data.get("func", {}).get(hex(entry_va & 0xFFFFFFFF))
        if not entry:
            return None
        alias = entry.get("alias")
        return str(alias) if alias else None

    def set_spawn_api(self, name: str, code_arg: str = "a0") -> None:
        """Mark a func as a task/thread spawn API (e.g. FreeRTOS xTaskCreate).

        `code_arg` is the ABI register that holds the entry function pointer
        (ESP-IDF / FreeRTOS: pxTaskCode in a0). Roadmap uses this to queue
        OS-invoked task bodies that never appear as direct call targets.
        """
        kind, _key, entry = self._find_entry(name)
        if entry is None:
            raise KeyError(f"no registered entry named {name!r}")
        if kind != "func":
            raise ValueError(f"{name!r} is kind {kind!r}, not func")
        arg = str(code_arg).strip().lower()
        if not re.fullmatch(r"a[0-7]", arg):
            raise ValueError(f"spawn code_arg must be a0..a7, got {code_arg!r}")
        prev = entry.get("spawn")
        if isinstance(prev, dict) and prev.get("code_arg") == arg:
            return
        entry["spawn"] = {"code_arg": arg}
        note = f"spawn API: code in {arg}"
        if note not in entry["notes"]:
            entry["notes"].append(note)
        self._save()

    def get_spawn_api(self, entry_va: int) -> dict | None:
        """Spawn metadata for a function VA, or None if not a spawn API."""
        entry = self.data.get("func", {}).get(hex(entry_va & 0xFFFFFFFF))
        if not entry:
            return None
        spawn = entry.get("spawn")
        return dict(spawn) if isinstance(spawn, dict) else None

    def set_func_io(self, name: str, reads: list[str] | None = None,
                    writes: list[str] | None = None, *, c: str | None = None,
                    source: str | None = None, merge: bool = True):
        """Record a function's interface contract: values it *requires*
        (`reads`) and values it *changes* (`writes`).

        Each entry is a register name (`a0`, `a1`, ...) or a variable /
        memory reference (`G12l`, `[a0]`, `S3m+0x8`). ROM prototypes
        (see `rom_abi.py`) fill these from C headers + the RV32 ABI;
        roadmap / manual analysis fill them for app code as evidence
        accumulates.

        With merge=True (default), new refs are unioned into any existing
        lists so a later observation never silently drops an earlier one.
        With merge=False, reads/writes are replaced outright (use when a
        header-derived contract should supersede a stale guess)."""
        kind, key, entry = self._find_entry(name)
        if entry is None:
            raise KeyError(f"no registered entry named {name!r}")
        if kind != "func":
            raise ValueError(f"{name!r} is kind {kind!r}, not func")
        if reads is not None:
            if merge and "reads" in entry:
                entry["reads"] = list(dict.fromkeys([*entry["reads"], *reads]))
            else:
                entry["reads"] = list(dict.fromkeys(reads))
        if writes is not None:
            if merge and "writes" in entry:
                entry["writes"] = list(dict.fromkeys([*entry["writes"], *writes]))
            else:
                entry["writes"] = list(dict.fromkeys(writes))
        if c:
            entry["c"] = c
        if source:
            entry["io_source"] = source
        self._save()

    def lookup(self, name: str) -> dict | None:
        kind, key, entry = self._find_entry(name)
        if entry is None:
            return None
        return {"kind": kind, "key": key, **entry}

    def rekey(self, old_kind: str, old_key: str, new_kind: str):
        """Move an entry from one kind's table to another, keyed the same
        way in the new table -- for fixing a kind mismatch found after
        the fact. Does NOT fix up the name's prefix/type suffix -- call
        rename() afterward if the old name no longer matches its new kind."""
        entry = self.data[old_kind].pop(old_key)
        self.data[new_kind][old_key] = entry
        self._save()

    def rename(self, old_name: str, dtype: str | None = None):
        """Give an entry a fresh, correctly-prefixed name (new sequential
        number for its current kind), keeping all its data. Two uses:
        (1) after a rekey(), when the old name's prefix no longer matches
        its new kind; (2) upgrading a `func` entry once its return type
        has actually been observed (a call's real return value/register
        content confirmed it) -- pass the confirmed dtype and the entry
        gains a type suffix it didn't have before. Omit dtype to keep
        whatever type (or lack of one) the entry already had."""
        kind, key, entry = self._find_entry(old_name)
        if entry is None:
            raise KeyError(f"no registered entry named {old_name!r}")
        if dtype is None:
            dtype = entry.get("type")
        elif dtype not in _TYPE_CODES:
            raise ValueError(f"unknown type code {dtype!r}, must be one of {_TYPE_CODES}")
        self.data["counters"][kind] += 1
        n = self.data["counters"][kind]
        suffix = "" if dtype is None else dtype
        entry["name"] = f"{_PREFIX[kind]}{n}{suffix}"
        entry["type"] = dtype
        self._save()
        return entry["name"]

    def _fixed_addr_lookup(self, addr: int):
        key = hex(addr)
        for kind in ("bss", "func", "label"):
            if key in self.data[kind]:
                return self.data[kind][key]["name"]
        return None

    def format_addr(self, addr: int) -> str:
        """Substitute a known name for an address if we have one (exact
        match on a bss global's, func's, or label's own address only),
        else just the hex."""
        name = self._fixed_addr_lookup(addr)
        return f"{name}@{hex(addr)}" if name else hex(addr)

    def classify_alloc_site(self, name: str) -> str | None:
        """Cheap heuristic over a heap entry's observed `_size` list,
        worth surfacing automatically rather than leaving a human to
        notice it: a call site that has only ever been seen requesting
        ONE distinct size is shaped like a type factory (allocating one
        specific struct/object type every time -- the size IS the type).
        A call site seen requesting SEVERAL distinct sizes is shaped
        like a generic wrapper instead (e.g. a calloc-shaped helper like
        F36, called by many different real sites each with their own
        size need). Returns None if there's no `_size` data yet (e.g.
        not a heap entry, or no allocation observed)."""
        _, _, entry = self._find_entry(name)
        if entry is None or not entry.get("_size"):
            return None
        sizes = entry["_size"]
        if len(sizes) == 1:
            return f"type-factory-shaped (always allocates {hex(sizes[0])} bytes)"
        return f"wrapper-shaped (allocates varying sizes: {', '.join(hex(s) for s in sizes)})"

    def dump(self):
        for kind in _KINDS:
            for key, entry in sorted(self.data[kind].items(), key=lambda kv: kv[1]["name"]):
                alias = entry.get("alias")
                alias_bit = f" aka {alias}" if alias else ""
                print(f"{entry['name']}{alias_bit} ({kind} @ {key}):")
                if entry.get("_size"):
                    sizes = ", ".join(hex(s) for s in entry["_size"])
                    classification = self.classify_alloc_site(entry["name"])
                    print(f"    _size: {sizes}  [{classification}]")
                for note in entry["notes"]:
                    print(f"    {note}")
                for off, field in sorted(entry.get("fields", {}).items(), key=lambda kv: int(kv[0], 16)):
                    count_str = f"[{field['count']}]" if field.get("count", 1) != 1 else ""
                    print(f"    +{off} ({field['type']}{count_str}): {field['note']}")
                for key, values in sorted(entry.get("_observed", {}).items()):
                    classification = self.classify_variance(entry["name"], key)
                    print(f"    observed {key}: {', '.join(values)}  [{classification}]")


registry = StructRegistry()

if __name__ == "__main__":
    registry.dump()
