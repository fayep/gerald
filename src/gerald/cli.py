"""gerald — map a firmware blob.

Named after Gerald of Wales (Giraldus Cambrensis), who made maps of places
he traveled. This tool makes maps of binaries.
"""
from __future__ import annotations

import argparse
import sys


def _cmd_roadmap(ns: argparse.Namespace) -> int:
    from gerald.roadmap import build
    from gerald.registry import StructRegistry
    import os
    from pathlib import Path

    if ns.registry:
        os.environ["GERALD_REGISTRY"] = ns.registry
        # Rebind the default registry module singleton if needed
        import gerald.registry as regmod
        regmod.registry = StructRegistry(Path(ns.registry))
        registry = regmod.registry
    else:
        from gerald.registry import registry

    entry = int(ns.address, 0)
    args = tuple(int(getattr(ns, f"a{i}"), 0) for i in range(8))
    gp = int(ns.gp, 0)
    build(
        entry,
        args=args,
        gp=gp,
        max_insns_per_func=ns.max_insns_per_func,
        max_functions=ns.max_functions,
        firmware=ns.firmware,
        registry=registry,
        preseed=ns.preseed,
        checkpoint=ns.checkpoint,
    )
    return 0


def _cmd_strace(ns: argparse.Namespace) -> int:
    from gerald.strace import strace

    entry = int(ns.address, 0)
    args = tuple(int(getattr(ns, f"a{i}"), 0) for i in range(8))
    gp = int(ns.gp, 0)
    stubs = [int(v, 0) for v in (ns.stub_return0 or [])]
    strace(
        entry,
        args=args,
        gp=gp,
        max_insns=ns.max_insns,
        firmware=ns.firmware,
        checkpoint=ns.checkpoint,
        stub_return0=stubs,
    )
    return 0


def _cmd_rom(ns: argparse.Namespace) -> int:
    from gerald.rom_symbols import rom_symbol_name, idf_root, load_rom_symbols
    from gerald.rom_abi import rom_func_io

    if ns.address is None:
        print(f"idf_root={idf_root()}")
        print(f"{len(load_rom_symbols())} ROM symbols loaded")
        return 0

    addr = int(ns.address, 0)
    name = rom_symbol_name(addr)
    io = rom_func_io(addr)
    print(f"{hex(addr)}: {name}")
    if io:
        if io.get("c"):
            print(f"  c: {io['c']}")
        print(f"  reads:  {io.get('reads')}")
        print(f"  writes: {io.get('writes')}")
        print(f"  source: {io.get('source')}")
    return 0 if name or io else 1


def _cmd_cfg(ns: argparse.Namespace) -> int:
    from gerald.cfg import FirmwareCFG

    fw = FirmwareCFG.load(ns.firmware, chip=ns.chip)
    fw.analyze(extra_seeds=[int(ns.function, 0)] if ns.function else None)
    print(f"analyzed {ns.firmware}: entry={hex(fw.img.entrypoint)} stats={fw.stats()}")
    if ns.function:
        va = int(ns.function, 0)
        print(f"callers of {hex(va)}: {[hex(c) for c in fw.callers_of(va)]}")
    return 0


def _cmd_fields(ns: argparse.Namespace) -> int:
    from gerald.fields import enumerate_fields, print_report

    stubs = [int(v, 0) for v in (ns.stub_return0 or [])]
    rep = enumerate_fields(
        int(ns.address, 0),
        source_size=ns.source_size,
        dest_sp=ns.dest_sp,
        dest_size=ns.dest_size,
        gp=int(ns.gp, 0),
        max_insns=ns.max_insns,
        firmware=ns.firmware,
        checkpoint=ns.checkpoint,
        stub_return0=stubs,
        fill_play=ns.fill_play,
        stub_dispatch=None if ns.no_stub_dispatch else 0x42025eaa,
    )
    print_report(rep)
    return 0


def _cmd_capture_spec(ns: argparse.Namespace) -> int:
    from gerald.capture_spec import CaptureSpec

    entry = int(ns.address, 0)
    stubs = [int(v, 0) for v in (ns.stub_return0 or [])]
    spec = CaptureSpec.from_strace_run(
        entry,
        checkpoint=ns.checkpoint,
        firmware=ns.firmware,
        max_insns=ns.max_insns,
        stub_return0=stubs or None,
        gp=int(ns.gp, 0) if ns.gp else None,
        byte_budget=ns.byte_budget,
        echo=ns.echo,
    )
    text = spec.to_json()
    if ns.output:
        with open(ns.output, "w", encoding="utf-8") as f:
            f.write(text)
            f.write("\n")
    else:
        print(text)
    return 0


def _cmd_registry_audit(ns: argparse.Namespace) -> int:
    """Classify registry func entries as high / medium / junk; optional prune."""
    import os
    from pathlib import Path

    from gerald.registry import StructRegistry
    from gerald.registry_trust import audit_funcs, format_audit, prune_junk

    path = Path(ns.registry) if ns.registry else Path(
        os.environ.get("GERALD_REGISTRY", "gerald_registry.json")
    )
    if not path.exists():
        print(f"no registry at {path}", file=sys.stderr)
        return 1
    reg = StructRegistry(path)
    report = audit_funcs(reg, firmware=ns.firmware, chip=ns.chip)
    print(format_audit(report, show=ns.show))
    if ns.prune_junk:
        removed = prune_junk(reg, report)
        print(f"\npruned {len(removed)} junk func(s) from {path}")
    return 0


def _cmd_capture_parse(ns: argparse.Namespace) -> int:
    from gerald.capture_parse import parse_capture_report_file

    ckpt = parse_capture_report_file(
        ns.log, ns.spec, source_checkpoint_path=ns.source_checkpoint,
        device=ns.device, as_of=ns.as_of,
    )
    import json
    text = json.dumps(ckpt, indent=2)
    if ns.output:
        with open(ns.output, "w", encoding="utf-8") as f:
            f.write(text)
            f.write("\n")
    else:
        print(text)
    return 0


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="gerald",
        description="Map a firmware blob (ESP32-C5 / RISC-V Unicorn roadmap).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    from gerald.targets.default import GP_VALUE

    r = sub.add_parser("roadmap", help="worklist-driven function-at-a-time map")
    r.add_argument("address", help="function entry VA, e.g. 0x408002be")
    for i in range(8):
        r.add_argument(f"--a{i}", default="0")
    r.add_argument(
        "--gp",
        default=hex(GP_VALUE),
        help=f"global pointer (default: {hex(GP_VALUE)} from target profile)",
    )
    r.add_argument("--max-insns-per-func", type=int, default=50_000)
    r.add_argument("--max-functions", type=int, default=40)
    r.add_argument("--firmware", default="firmware.bin")
    r.add_argument("--registry", default=None, help="path for gerald_registry.json")
    r.add_argument(
        "--preseed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="preseed worklist with registry functions (default: on)",
    )
    r.add_argument(
        "--checkpoint",
        default=None,
        help="JSON checkpoint (regs/memory) applied after each reset_state",
    )
    r.set_defaults(func=_cmd_roadmap)

    s = sub.add_parser("strace", help="signature-aware call trace from an entry")
    s.add_argument("address", help="function entry VA")
    for i in range(8):
        s.add_argument(f"--a{i}", default="0")
    s.add_argument("--gp", default=hex(GP_VALUE))
    s.add_argument("--max-insns", type=int, default=300_000)
    s.add_argument("--firmware", default="firmware.bin")
    s.add_argument(
        "--checkpoint",
        default=None,
        help="JSON checkpoint (regs/memory); needed for fileload struct setup",
    )
    s.add_argument(
        "--stub-return0",
        action="append",
        default=[],
        help="stub VA as instant a0=0 return (repeatable); e.g. fileload_validate",
    )
    s.set_defaults(func=_cmd_strace)

    rom = sub.add_parser("rom", help="look up ESP-IDF ROM symbol + ABI")
    rom.add_argument("address", nargs="?", default=None, help="ROM VA, e.g. 0x40000018")
    rom.set_defaults(func=_cmd_rom)

    c = sub.add_parser("cfg", help="recursive-descent CFG over an app image")
    c.add_argument("--firmware", required=True)
    c.add_argument("--chip", default="esp32c5")
    c.add_argument("--function", default=None, help="report one function VA")
    c.set_defaults(func=_cmd_cfg)

    f = sub.add_parser(
        "fields",
        help="enumerate struct field offsets by tracing a constructor",
    )
    f.add_argument("address", help="constructor entry VA, e.g. 0x4201a0ee")
    f.add_argument("--source-size", type=lambda s: int(s, 0), default=0x500)
    f.add_argument(
        "--dest-sp",
        type=lambda s: int(s, 0),
        default=8,
        help="dest struct offset from SP (fileload download-task: 8)",
    )
    f.add_argument("--dest-size", type=lambda s: int(s, 0), default=0x4b0)
    f.add_argument("--gp", default=hex(GP_VALUE))
    f.add_argument("--max-insns", type=int, default=80_000)
    f.add_argument("--firmware", default="firmware.bin")
    f.add_argument("--checkpoint", default=None)
    f.add_argument("--stub-return0", action="append", default=[])
    f.add_argument(
        "--fill-play",
        action="store_true",
        help="seed source msg with play type/MAC/chunk markers",
    )
    f.add_argument(
        "--no-stub-dispatch",
        action="store_true",
        help="do not stub fileload_dispatch (0x42025eaa)",
    )
    f.set_defaults(func=_cmd_fields)

    cs = sub.add_parser(
        "capture-spec",
        help="build a CaptureSpec from one checkpoint-driven strace run",
    )
    cs.add_argument("address", help="function entry VA")
    cs.add_argument(
        "--checkpoint",
        required=True,
        help="JSON checkpoint (regs/memory); required for a concrete path",
    )
    cs.add_argument("--firmware", default="firmware.bin")
    cs.add_argument("--gp", default=None, help="override gp (default: checkpoint or target)")
    cs.add_argument("--max-insns", type=int, default=300_000)
    cs.add_argument(
        "--stub-return0",
        action="append",
        default=[],
        help="stub VA as instant a0=0 return (repeatable)",
    )
    cs.add_argument(
        "--byte-budget",
        type=lambda s: int(s, 0),
        default=0x1800,
        help="max bytes of MemRanges to keep after merge/rank (default 0x1800)",
    )
    cs.add_argument("--output", "-o", default=None, help="write JSON here (default: stdout)")
    cs.add_argument(
        "--echo",
        action="store_true",
        help="print strace log while collecting (default: quiet)",
    )
    cs.set_defaults(func=_cmd_capture_spec)

    ra = sub.add_parser(
        "registry-audit",
        help="trust-signal for registry funcs (high/medium/junk); optional --prune-junk",
    )
    ra.add_argument("--registry", default=None, help="path for gerald_registry.json")
    ra.add_argument("--firmware", default="firmware.bin")
    ra.add_argument("--chip", default="esp32c5")
    ra.add_argument(
        "--show",
        choices=("all", "junk", "medium", "high"),
        default="junk",
        help="which tier to list (default: junk); summary always printed",
    )
    ra.add_argument(
        "--prune-junk",
        action="store_true",
        help="delete junk func entries (bad openers) from the registry",
    )
    ra.set_defaults(func=_cmd_registry_audit)

    cp = sub.add_parser(
        "capture-parse",
        help="parse a build_capture_patch.py UART report into a device_snapshot checkpoint",
    )
    cp.add_argument("log", help="path to a serial_log.py capture (or any text with CAP off=.../hex=... lines)")
    cp.add_argument("spec", help="path to the CaptureSpec JSON that generated the capture cave")
    cp.add_argument(
        "--source-checkpoint",
        default=None,
        help="original checkpoint used to generate the spec, to carry stubs/stub_return0 forward",
    )
    cp.add_argument("--device", default=None)
    cp.add_argument("--as-of", default=None)
    cp.add_argument("--output", "-o", default=None, help="write JSON here (default: stdout)")
    cp.set_defaults(func=_cmd_capture_parse)

    ns = p.parse_args(argv)
    try:
        code = ns.func(ns)
    except KeyboardInterrupt:
        code = 130
    sys.exit(code if code is not None else 0)
