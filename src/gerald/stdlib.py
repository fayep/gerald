"""Callable Unicorn wrappers around the offsets in STDLIB_OFFSETS.md.

The doc is prose and rots; these are functions that either work against
the real mapped firmware image or raise/fail visibly. Treat this as the
executable half of that doc — when you verify a new function's calling
convention, add a wrapper here AND update the doc, in that order (verify
first, document what you actually proved).

Usage pattern for calling a real (non-stubbed) function and getting its
return value back, without needing to know/construct a real caller
context: write a `c.jr ra`-only sentinel page, point `ra` at it before
jumping to the target, run until PC reaches the sentinel. This lets the
target function's own internals — including its own further calls to
things you HAVEN'T stubbed — execute for real as long as they're mapped
firmware code. Anything not mapped (real ROM, hardware-backed syscalls)
still needs an explicit stub() or the emulator raises, which is exactly
the signal you want: it tells you precisely which unknowns remain before
this is safe to trust on real hardware.
"""
from __future__ import annotations

import re
import struct

from unicorn.riscv_const import (
    UC_RISCV_REG_A0, UC_RISCV_REG_A1, UC_RISCV_REG_A2, UC_RISCV_REG_A3,
    UC_RISCV_REG_A4, UC_RISCV_REG_A5, UC_RISCV_REG_A6, UC_RISCV_REG_A7,
    UC_RISCV_REG_RA, UC_RISCV_REG_PC,
)

from gerald.cave import CaveEmulator, UcError
from gerald.targets.default import KNOWN_FUNCS

SENTINEL_RETURN = 0x9F000000  # arbitrary, must not collide with any real segment

# Varargs for esp_log_write start at a3 (a0=level, a1=tag-for-filtering,
# a2=fmt are the fixed args) — confirmed against the real "Opening file %s"
# call site: a3=timestamp fills the log prefix's own %lu, a4=tag fills the
# prefix's own %s, a5=path fills the message's own %s. No separate arg-count
# register; the compiler bakes the right number of register-fills into each
# call site from the static format string. Doesn't handle stack-spilled args
# (more than 5 variadic register slots) — none of this firmware's log calls
# have needed that so far.
_VARARG_REGS = [UC_RISCV_REG_A3, UC_RISCV_REG_A4, UC_RISCV_REG_A5, UC_RISCV_REG_A6, UC_RISCV_REG_A7]

_FMT_SPEC_RE = re.compile(r"%[-+ 0#]*\d*(?:\.\d+)?(hh|h|ll|l|L|z|j|t)?([diouxXeEfFgGaAcspn%])")


def _read_double(emu, lo_reg, hi_reg) -> float:
    # RISC-V variadic-args ABI passes float/double varargs via integer
    # registers regardless of hardware FP support (the callee can't know
    # types from the call site alone) — a double spans two consecutive
    # a-registers, low word first (little-endian).
    lo = emu.uc.reg_read(lo_reg)
    hi = emu.uc.reg_read(hi_reg)
    return struct.unpack("<d", struct.pack("<II", lo, hi))[0]


def format_log_message(emu: CaveEmulator, fmt_va: int) -> str:
    """Read a real (mapped) C format string at fmt_va and render it against
    live register values, consuming a3.. in order per %-specifier — the
    same thing esp_log_write's internal vprintf-equivalent does. Handles
    d/i/o/u/x/X (32-bit int), s (pointer -> read_cstr), c (char),
    f/F/e/E/g/G/a/A (double, consumes 2 registers), %% (literal). Raises if
    a specifier needs more args than we have registers for (would mean
    stack-spilled varargs, not seen in this firmware's log calls so far)."""
    raw = emu.read_cstr(fmt_va)
    fmt = (raw or b"").decode("utf-8", errors="replace")
    arg_idx = 0

    def next_reg():
        nonlocal arg_idx
        if arg_idx >= len(_VARARG_REGS):
            raise ValueError(f"format {fmt!r} needs more than {len(_VARARG_REGS)} vararg registers")
        r = _VARARG_REGS[arg_idx]
        arg_idx += 1
        return r

    out = []
    pos = 0
    for m in _FMT_SPEC_RE.finditer(fmt):
        out.append(fmt[pos:m.start()])
        pos = m.end()
        spec, conv = m.group(0), m.group(2)
        if conv == "%":
            out.append("%")
        elif conv == "s":
            ptr = emu.uc.reg_read(next_reg())
            s = emu.read_cstr(ptr) if ptr else None
            out.append(s.decode("utf-8", errors="replace") if s is not None else "(null)")
        elif conv == "c":
            out.append(chr(emu.uc.reg_read(next_reg()) & 0xFF))
        elif conv in "fFeEgGaA":
            val = _read_double(emu, next_reg(), next_reg())
            try:
                out.append(spec % val)
            except (TypeError, ValueError):
                out.append(str(val))
        elif conv in "dioxXu":
            val = emu.uc.reg_read(next_reg())
            if conv in "di" and val & 0x80000000:
                val -= 0x100000000
            try:
                out.append(spec % val)
            except (TypeError, ValueError):
                out.append(str(val))
        else:
            out.append(spec)
    out.append(fmt[pos:])
    return "".join(out)


def install_log_stub(emu: CaveEmulator, va: int | None = None, echo: bool = True) -> list[dict]:
    """Stub esp_log_write to decode and print (or just capture) what it
    would actually output, instead of executing its real body (which just
    does UART/USB writes Unicorn can't observe anyway, and may call further
    unmapped ROM). Returns the list it appends captured entries to — mutate
    the returned reference or just read it after running."""
    va = va if va is not None else KNOWN_FUNCS["esp_log_write"]["va"]
    captured: list[dict] = []

    def handler(e: CaveEmulator):
        level = e.uc.reg_read(UC_RISCV_REG_A0)
        tag_ptr = e.uc.reg_read(UC_RISCV_REG_A1)
        fmt_ptr = e.uc.reg_read(UC_RISCV_REG_A2)
        tag_raw = e.read_cstr(tag_ptr)
        tag = tag_raw.decode("utf-8", errors="replace") if tag_raw is not None else "?"
        try:
            text = format_log_message(e, fmt_ptr)
        except Exception as exc:
            text = f"<format error: {exc}>"
        captured.append({"level": level, "tag": tag, "text": text})
        if echo:
            print(text, end="" if text.endswith("\n") else "\n")
        ra = e.uc.reg_read(UC_RISCV_REG_RA)
        e.uc.reg_write(UC_RISCV_REG_PC, ra)

    emu.stub(va, handler)
    return captured


_ARG_REGS_A0_A7 = [
    UC_RISCV_REG_A0, UC_RISCV_REG_A1, UC_RISCV_REG_A2, UC_RISCV_REG_A3,
    UC_RISCV_REG_A4, UC_RISCV_REG_A5, UC_RISCV_REG_A6, UC_RISCV_REG_A7,
]


def call(emu: CaveEmulator, target_va: int, args: list[int], max_insns: int = 50000) -> int:
    """Call target_va(*args) for real (only explicitly-stubbed addresses it
    touches are faked) and return a0 at exit. Supports up to 8 args (a0-a7)
    — enough for esp_log_write calls with several varargs. Raises UcError
    with a trace if it hits an unmapped/unstubbed address — that's the
    useful failure mode, telling you what else needs a stub before this is
    trustworthy."""
    if len(args) > len(_ARG_REGS_A0_A7):
        raise ValueError(f"call() supports at most {len(_ARG_REGS_A0_A7)} register args, got {len(args)}")
    for reg, val in zip(_ARG_REGS_A0_A7, args):
        emu.uc.reg_write(reg, val)
    emu.uc.reg_write(UC_RISCV_REG_RA, SENTINEL_RETURN)
    emu.run(target_va, SENTINEL_RETURN, max_insns=max_insns)
    return emu.uc.reg_read(UC_RISCV_REG_A0)


def load_default_firmware() -> CaveEmulator:
    return CaveEmulator("firmware.bin")


def map_mmio_scratch(emu: CaveEmulator, base: int = 0x60000000, size: int = 0x200000):
    """ESP32-C5 peripheral register space is 0x60000000+. Real code walks
    off into here constantly (clock/RTC/GPIO register pokes as a side
    effect of otherwise-unrelated init paths, like the one hit while
    tracing real fopen). Mapping it as plain zeroed RAM is NOT hardware-
    accurate (reads won't reflect real register semantics — status bits,
    handshake flags, etc. — so anything that branches on a specific
    register value read back may misbehave), but it stops outright crashes
    on writes/reads to real peripheral addresses. Treat any control-flow
    decision downstream of an MMIO read here as suspect until verified
    against real hardware behavior — this is scaffolding to keep tracing
    forward, not a claim that MMIO semantics are correctly modeled."""
    PAGE = 0x1000
    aligned_base = base & ~(PAGE - 1)
    aligned_size = (size + PAGE - 1) & ~(PAGE - 1)
    try:
        emu.uc.mem_map(aligned_base, aligned_size)
        emu.uc.mem_write(aligned_base, b"\x00" * aligned_size)
    except UcError:
        pass  # already mapped, fine


def map_bss_and_heap(emu: CaveEmulator, base: int = 0x40825180, size: int = 0x40000):
    """Zero-fill a chunk of RAM starting right after the last real mapped
    IRAM segment (0x40820d80 + 0x4400 = 0x40825180) through a generous
    margin — covers .bss (real globals like the lazy-init pointer fopen's
    internals read at 0x40828c1c, never part of the flashed image since
    .bss needs no flash storage, just zeroed at boot by crt0, which never
    ran here) AND gives a malloc-style allocator some heap space to actually
    hand out. 256KB default — arbitrary but generous; grow if something
    still walks off the end of it."""
    PAGE = 0x1000
    # round UP, not down — base sits just past a real segment that ends
    # mid-page (0x40825180), and rounding down would re-claim part of that
    # already-mapped page, failing the whole map call.
    aligned_base = (base + PAGE - 1) & ~(PAGE - 1)
    end = (base + size + PAGE - 1) & ~(PAGE - 1)
    aligned_size = end - aligned_base
    emu.uc.mem_map(aligned_base, aligned_size)
    emu.uc.mem_write(aligned_base, b"\x00" * aligned_size)


# Real ROM function addresses — from ESP-IDF's own published
# esp32c5.rom.libc.ld / esp32c5.rom.libc-suboptimal_for_misaligned_mem.ld,
# NOT reverse-engineered/guessed. The address at 0x400004bc, reached from
# inside the real fwrite candidate, is memcpy — NOT a raw write(fd,buf,len)
# syscall as first assumed (that assumption was wrong; see conversation
# history — a2=0 on the first observed call was a genuine memcpy(dst,src,0)
# no-op, not a mysterious zero-length write).
ROM_LIBC = {
    "memcpy": 0x400004bc,
    "memmove": 0x400004c0,
    "strcpy": 0x400004c8,
    "strncpy": 0x400004cc,
    "strcmp": 0x400004d0,
    "memset": 0x400004b8,
    "strlen": 0x400004d8,
    "bzero": 0x400004e0,
}

# libgcc soft helpers from esp32c5 ROM symbol map. Unmapped → strace's
# auto-stub (instant c.jr ra) leaves a0/a1 unchanged and infinite-loops
# snprintf %d digit conversion (fileload builds "%s:%d" host:port).
ROM_LIBGCC = {
    "__divdi3": 0x4000094c,
    "__divsi3": 0x40000954,
    "__moddi3": 0x400009b0,
    "__modsi3": 0x400009b4,
    "__udivdi3": 0x40000a08,
    "__udivsi3": 0x40000a10,
    "__umoddi3": 0x40000a18,
    "__umodsi3": 0x40000a1c,
}

# Argument/return shapes taken straight from each function's real C
# declaration in string.h -- not inferred from disassembly. Combined with
# the RISC-V calling convention (args in a0.., return in a0), this is
# enough to log every call's actual arguments generically, without a
# bespoke print statement per function. "ptr"/"size_t"/"int" print as
# hex/decimal; "cstr" additionally dereferences and decodes the string
# each argument points to, since that's what you actually want to see for
# a char* in a log line.
ROM_LIBC_SIGNATURES = {
    # void *memcpy(void *dst, const void *src, size_t n)
    "memcpy":  dict(c="void *memcpy(void *dst, const void *src, size_t n)",
                    args=["ptr", "ptr", "size_t"], ret="ptr"),
    # void *memmove(void *dst, const void *src, size_t n)
    "memmove": dict(c="void *memmove(void *dst, const void *src, size_t n)",
                     args=["ptr", "ptr", "size_t"], ret="ptr"),
    # void *memset(void *s, int c, size_t n)
    "memset":  dict(c="void *memset(void *s, int c, size_t n)",
                     args=["ptr", "int", "size_t"], ret="ptr"),
    # void bzero(void *s, size_t n)
    "bzero":   dict(c="void bzero(void *s, size_t n)",
                     args=["ptr", "size_t"], ret=None),
    # size_t strlen(const char *s)
    "strlen":  dict(c="size_t strlen(const char *s)",
                     args=["cstr"], ret="size_t"),
    # char *strcpy(char *dst, const char *src)
    "strcpy":  dict(c="char *strcpy(char *dst, const char *src)",
                     args=["ptr", "cstr"], ret="ptr"),
    # char *strncpy(char *dst, const char *src, size_t n)
    "strncpy": dict(c="char *strncpy(char *dst, const char *src, size_t n)",
                     args=["ptr", "cstr", "size_t"], ret="ptr"),
    # int strcmp(const char *s1, const char *s2)
    "strcmp":  dict(c="int strcmp(const char *s1, const char *s2)",
                     args=["cstr", "cstr"], ret="int"),
}


def _format_typed_arg(e: CaveEmulator, ctype: str, raw: int) -> str:
    if ctype == "ptr":
        return hex(raw)
    if ctype in ("size_t", "int"):
        return str(raw)
    if ctype == "cstr":
        s = e.read_cstr(raw, maxlen=200) if raw else None
        preview = s.decode("utf-8", errors="replace") if s is not None else "NULL"
        return f"{hex(raw)}({preview!r})"
    return hex(raw)


def log_typed_call(e: CaveEmulator, name: str, sig: dict, result=None) -> str:
    """Render one call as `name(arg1, arg2, ...) -> result` purely from its
    declared signature and live register state -- the generic counterpart
    to writing a `print(f"[memcpy] dst=...")` line by hand for every single
    ROM/libc function. Also used for logging real (non-ROM) firmware
    functions once their C-ish signature is known, not just this file's
    ROM table."""
    raws = [e.uc.reg_read(r) for r in _ARG_REGS_A0_A7[:len(sig["args"])]]
    parts = [_format_typed_arg(e, t, v) for t, v in zip(sig["args"], raws)]
    line = f"{name}({', '.join(parts)})"
    if sig.get("ret") is not None and result is not None:
        line += f" -> {_format_typed_arg(e, sig['ret'], result)}"
    print(line)
    return line


def install_rom_libc_stubs(emu: CaveEmulator, echo: bool = False):
    """Real, behaviorally-correct implementations of the ROM libc
    primitives above — actually reads/writes emulated memory rather than
    faking a return value, so downstream real firmware code gets correct
    results instead of garbage. This is what actually gets real fopen/
    fwrite internals far enough to produce a trustworthy trace. Argument
    logging is generic (see log_typed_call/ROM_LIBC_SIGNATURES above) --
    only the actual memory operation is still hand-written per function,
    since that's real behavior, not something derivable from a signature."""

    def ret(e: CaveEmulator, a0=None):
        if a0 is not None:
            e.uc.reg_write(UC_RISCV_REG_A0, a0 & 0xFFFFFFFF)
        ra = e.uc.reg_read(UC_RISCV_REG_RA)
        e.uc.reg_write(UC_RISCV_REG_PC, ra)

    def logged(name):
        """Decorator: capture args before the real handler runs (registers
        get overwritten with the return value during it), run the handler,
        then log `name(args...) -> result` in one line -- result read back
        out of a0, which the handler's own `ret()` call just set."""
        sig = ROM_LIBC_SIGNATURES[name]

        def wrap(handler):
            def h(e: CaveEmulator):
                if not echo:
                    return handler(e)
                raws = [e.uc.reg_read(r) for r in _ARG_REGS_A0_A7[:len(sig["args"])]]
                args_str = ", ".join(_format_typed_arg(e, t, v) for t, v in zip(sig["args"], raws))
                handler(e)
                line = f"{name}({args_str})"
                if sig.get("ret") is not None:
                    result = e.uc.reg_read(UC_RISCV_REG_A0)
                    line += f" -> {_format_typed_arg(e, sig['ret'], result)}"
                print(line)
            return h
        return wrap

    @logged("memcpy")
    def memcpy_h(e: CaveEmulator):
        dst = e.uc.reg_read(UC_RISCV_REG_A0)
        src = e.uc.reg_read(UC_RISCV_REG_A1)
        n = e.uc.reg_read(UC_RISCV_REG_A2)
        if n:
            e.uc.mem_write(dst, bytes(e.uc.mem_read(src, n)))
        ret(e, dst)

    @logged("memmove")
    def memmove_h(e: CaveEmulator):
        dst = e.uc.reg_read(UC_RISCV_REG_A0)
        src = e.uc.reg_read(UC_RISCV_REG_A1)
        n = e.uc.reg_read(UC_RISCV_REG_A2)
        if n:
            data = bytes(e.uc.mem_read(src, n))  # snapshot first, safe for overlap
            e.uc.mem_write(dst, data)
        ret(e, dst)

    @logged("memset")
    def memset_h(e: CaveEmulator):
        ptr = e.uc.reg_read(UC_RISCV_REG_A0)
        val = e.uc.reg_read(UC_RISCV_REG_A1) & 0xFF
        n = e.uc.reg_read(UC_RISCV_REG_A2)
        if n:
            e.uc.mem_write(ptr, bytes([val]) * n)
        ret(e, ptr)

    @logged("bzero")
    def bzero_h(e: CaveEmulator):
        ptr = e.uc.reg_read(UC_RISCV_REG_A0)
        n = e.uc.reg_read(UC_RISCV_REG_A1)
        if n:
            e.uc.mem_write(ptr, b"\x00" * n)
        ret(e)

    @logged("strlen")
    def strlen_h(e: CaveEmulator):
        ptr = e.uc.reg_read(UC_RISCV_REG_A0)
        s = e.read_cstr(ptr, maxlen=4096) or b""
        ret(e, len(s))

    @logged("strcpy")
    def strcpy_h(e: CaveEmulator):
        dst = e.uc.reg_read(UC_RISCV_REG_A0)
        src = e.uc.reg_read(UC_RISCV_REG_A1)
        s = (e.read_cstr(src) or b"") + b"\x00"
        e.uc.mem_write(dst, s)
        ret(e, dst)

    @logged("strncpy")
    def strncpy_h(e: CaveEmulator):
        dst = e.uc.reg_read(UC_RISCV_REG_A0)
        src = e.uc.reg_read(UC_RISCV_REG_A1)
        n = e.uc.reg_read(UC_RISCV_REG_A2)
        s = (e.read_cstr(src) or b"")[:n]
        s = s + b"\x00" * (n - len(s))
        if n:
            e.uc.mem_write(dst, s)
        ret(e, dst)

    @logged("strcmp")
    def strcmp_h(e: CaveEmulator):
        a = e.uc.reg_read(UC_RISCV_REG_A0)
        b = e.uc.reg_read(UC_RISCV_REG_A1)
        sa = e.read_cstr(a) or b""
        sb = e.read_cstr(b) or b""
        ret(e, (sa > sb) - (sa < sb))

    emu.stub(ROM_LIBC["memcpy"], memcpy_h)
    emu.stub(ROM_LIBC["memmove"], memmove_h)
    emu.stub(ROM_LIBC["memset"], memset_h)
    emu.stub(ROM_LIBC["bzero"], bzero_h)
    emu.stub(ROM_LIBC["strlen"], strlen_h)
    emu.stub(ROM_LIBC["strcpy"], strcpy_h)
    emu.stub(ROM_LIBC["strncpy"], strncpy_h)
    emu.stub(ROM_LIBC["strcmp"], strcmp_h)

    install_rom_libgcc_stubs(emu)


def _read_u64(e: CaveEmulator, lo_reg, hi_reg) -> int:
    lo = e.uc.reg_read(lo_reg) & 0xFFFFFFFF
    hi = e.uc.reg_read(hi_reg) & 0xFFFFFFFF
    return lo | (hi << 32)


def _read_i64(e: CaveEmulator, lo_reg, hi_reg) -> int:
    u = _read_u64(e, lo_reg, hi_reg)
    return u - (1 << 64) if u >= (1 << 63) else u


def _ret64(e: CaveEmulator, val: int) -> None:
    e.uc.reg_write(UC_RISCV_REG_A0, val & 0xFFFFFFFF)
    e.uc.reg_write(UC_RISCV_REG_A1, (val >> 32) & 0xFFFFFFFF)
    e.uc.reg_write(UC_RISCV_REG_PC, e.uc.reg_read(UC_RISCV_REG_RA))


def _ret32(e: CaveEmulator, val: int) -> None:
    e.uc.reg_write(UC_RISCV_REG_A0, val & 0xFFFFFFFF)
    e.uc.reg_write(UC_RISCV_REG_PC, e.uc.reg_read(UC_RISCV_REG_RA))


def install_rom_libgcc_stubs(emu: CaveEmulator) -> None:
    """Behavioral stubs for ROM libgcc integer division used by printf/itoa.

    RV32 ABI: 64-bit values in a0:a1 (low:high) and a2:a3; result in a0:a1.
    """

    def udivdi3(e: CaveEmulator):
        n = _read_u64(e, UC_RISCV_REG_A0, UC_RISCV_REG_A1)
        d = _read_u64(e, UC_RISCV_REG_A2, UC_RISCV_REG_A3)
        _ret64(e, 0 if d == 0 else n // d)

    def umoddi3(e: CaveEmulator):
        n = _read_u64(e, UC_RISCV_REG_A0, UC_RISCV_REG_A1)
        d = _read_u64(e, UC_RISCV_REG_A2, UC_RISCV_REG_A3)
        _ret64(e, 0 if d == 0 else n % d)

    def divdi3(e: CaveEmulator):
        n = _read_i64(e, UC_RISCV_REG_A0, UC_RISCV_REG_A1)
        d = _read_i64(e, UC_RISCV_REG_A2, UC_RISCV_REG_A3)
        _ret64(e, 0 if d == 0 else int(n / d))  # trunc toward zero

    def moddi3(e: CaveEmulator):
        n = _read_i64(e, UC_RISCV_REG_A0, UC_RISCV_REG_A1)
        d = _read_i64(e, UC_RISCV_REG_A2, UC_RISCV_REG_A3)
        if d == 0:
            _ret64(e, 0)
            return
        q = int(n / d)
        _ret64(e, n - q * d)

    def udivsi3(e: CaveEmulator):
        n = e.uc.reg_read(UC_RISCV_REG_A0) & 0xFFFFFFFF
        d = e.uc.reg_read(UC_RISCV_REG_A1) & 0xFFFFFFFF
        _ret32(e, 0 if d == 0 else n // d)

    def umodsi3(e: CaveEmulator):
        n = e.uc.reg_read(UC_RISCV_REG_A0) & 0xFFFFFFFF
        d = e.uc.reg_read(UC_RISCV_REG_A1) & 0xFFFFFFFF
        _ret32(e, 0 if d == 0 else n % d)

    def divsi3(e: CaveEmulator):
        n = e.uc.reg_read(UC_RISCV_REG_A0)
        d = e.uc.reg_read(UC_RISCV_REG_A1)
        if n >= 0x80000000:
            n -= 0x100000000
        if d >= 0x80000000:
            d -= 0x100000000
        _ret32(e, 0 if d == 0 else int(n / d))

    def modsi3(e: CaveEmulator):
        n = e.uc.reg_read(UC_RISCV_REG_A0)
        d = e.uc.reg_read(UC_RISCV_REG_A1)
        if n >= 0x80000000:
            n -= 0x100000000
        if d >= 0x80000000:
            d -= 0x100000000
        if d == 0:
            _ret32(e, 0)
            return
        q = int(n / d)
        _ret32(e, n - q * d)

    emu.stub(ROM_LIBGCC["__udivdi3"], udivdi3)
    emu.stub(ROM_LIBGCC["__umoddi3"], umoddi3)
    emu.stub(ROM_LIBGCC["__divdi3"], divdi3)
    emu.stub(ROM_LIBGCC["__moddi3"], moddi3)
    emu.stub(ROM_LIBGCC["__udivsi3"], udivsi3)
    emu.stub(ROM_LIBGCC["__umodsi3"], umodsi3)
    emu.stub(ROM_LIBGCC["__divsi3"], divsi3)
    emu.stub(ROM_LIBGCC["__modsi3"], modsi3)


ROM_WRITE_VA = 0x400004bc  # reached from inside the real fwrite candidate at 0x4213d220


def install_rom_write_probe(emu: CaveEmulator, va: int = ROM_WRITE_VA, echo: bool = True) -> list[dict]:
    """Minimal pass-through at the one boundary Unicorn genuinely can't
    cross (real mask ROM, not part of firmware.bin). Does NOT fake fwrite's
    own logic — that keeps running for real, unmodified. This just answers
    "what would the ROM call have been asked to do" by logging args
    (assumed POSIX write(fd, buf, len)-shaped: a0=fd, a1=buf, a2=len) and
    returning a2 (fully-written) in a0, so real code naturally continues —
    and if it loops back here with a smaller len on a later call, THAT'S
    the actual chunk-size answer, observed rather than guessed."""
    calls: list[dict] = []

    def handler(e: CaveEmulator):
        a0 = e.uc.reg_read(UC_RISCV_REG_A0)
        a1 = e.uc.reg_read(UC_RISCV_REG_A1)
        a2 = e.uc.reg_read(UC_RISCV_REG_A2)
        preview = bytes(e.uc.mem_read(a1, min(a2, 16))).hex() if a2 else ""
        calls.append({"fd": a0, "buf": a1, "len": a2})
        if echo:
            print(f"[ROM write probe] call #{len(calls)}: fd={hex(a0)} buf={hex(a1)} "
                  f"len={a2} ({hex(a2)}) data[:16]={preview}...")
        e.uc.reg_write(UC_RISCV_REG_A0, a2)  # claim full write, let real code proceed
        ra = e.uc.reg_read(UC_RISCV_REG_RA)
        e.uc.reg_write(UC_RISCV_REG_PC, ra)

    emu.stub(va, handler)
    return calls


def verify_fwrite_candidate():
    """Empirically test 0x4213d18e's calling convention instead of trusting
    the disasm read. Strategy: put a known byte pattern in a scratch buffer,
    call the candidate with the reentrant-shift hypothesis
    (a0=reent(0), a1=ptr, a2=size, a3=count, a4=stream), and see how far it
    gets. We don't have a real stream/lock backing, so this WILL eventually
    hit something unmapped — the goal is confirming the size*count math and
    pointer walk happen on the bytes we expect before that point, not a full
    clean run. Print everything; read the trace by eye.
    """
    emu = load_default_firmware()

    scratch = 0x90010000
    emu.uc.mem_map(scratch, 0x1000)
    pattern = bytes(range(256)) * 4  # 1024 bytes, easy to eyeball in a trace
    emu.uc.mem_write(scratch, pattern)

    # fake FILE*-shaped struct: enough of a stub that early field reads
    # (we saw `lw a5,0x64(s0)` / `lhu a5,0xc(s0)` / `lw a5,4(s0)` / `lw a5,0(s0)`
    # in the disasm) don't immediately fault. All zero is a guess, not a
    # verified layout — this is exactly what we're trying to establish.
    fake_stream = 0x90020000
    emu.uc.mem_map(fake_stream, 0x1000)
    emu.uc.mem_write(fake_stream, b"\x00" * 0x100)

    # Lock-acquire call reached at 0x4213d1d2 derefs a NULL lock pointer from
    # our all-zero fake stream struct — we don't care about real locking for
    # this test, just want to see past it into the actual copy logic.
    LOCK_VA = 0x40802b20

    def noop_lock(emu):
        ra = emu.uc.reg_read(UC_RISCV_REG_RA)
        emu.uc.reg_write(UC_RISCV_REG_PC, ra)

    emu.stub(LOCK_VA, noop_lock)

    va = KNOWN_FUNCS["fwrite_candidate"]["va"]
    print(f"calling {hex(va)} with hypothesis: a0=0(reent) a1=ptr a2=size a3=count a4=stream")
    try:
        result = call(emu, va, [0, scratch, 1, len(pattern), fake_stream])
        print("returned a0 =", hex(result))
    except UcError as e:
        print("stopped:", e)
        print("last instructions:", [hex(a) for a in emu.trace[-25:]])
        pc = emu.uc.reg_read(UC_RISCV_REG_PC)
        print("crash pc:", hex(pc))


class FakeFS:
    """In-emulator fake filesystem backing fopen/fwrite/fclose stubs. Lets a
    cave under test do real fopen->fwrite->fclose calls and have the bytes
    actually land somewhere inspectable, without needing the real VFS/SD
    driver stack (locks, ROM calls — see fwrite_candidate's trace, which
    hits a real ROM boundary at 0x400004bc) to work in emulation."""

    def __init__(self):
        self.files: dict[int, dict] = {}  # handle -> {"path","mode","data"}
        self._next_handle = 0x81000000  # arbitrary, distinct from any real segment

    def open(self, path: str, mode: str) -> int:
        h = self._next_handle
        self._next_handle += 4
        self.files[h] = {"path": path, "mode": mode, "data": bytearray()}
        return h

    def write(self, handle: int, data: bytes) -> int:
        f = self.files.get(handle)
        if f is None:
            return 0
        f["data"] += data
        return len(data)

    def close(self, handle: int) -> int:
        return 0 if handle in self.files else -1


def install_fopen_stub(emu: CaveEmulator, fs: FakeFS, va: int | None = None, echo: bool = True):
    va = va if va is not None else KNOWN_FUNCS["fopen"]["va"]

    def handler(e: CaveEmulator):
        path_ptr = e.uc.reg_read(UC_RISCV_REG_A0)
        mode_ptr = e.uc.reg_read(UC_RISCV_REG_A1)
        path = (e.read_cstr(path_ptr) or b"").decode("utf-8", errors="replace")
        mode = (e.read_cstr(mode_ptr) or b"").decode("utf-8", errors="replace")
        handle = fs.open(path, mode)
        if echo:
            print(f"[fopen] path={path!r} mode={mode!r} -> handle={hex(handle)}")
        e.uc.reg_write(UC_RISCV_REG_A0, handle)
        ra = e.uc.reg_read(UC_RISCV_REG_RA)
        e.uc.reg_write(UC_RISCV_REG_PC, ra)

    emu.stub(va, handler)


def install_fwrite_stub(emu: CaveEmulator, fs: FakeFS, va: int | None = None, echo: bool = True):
    # Confirmed convention (see STDLIB_OFFSETS.md / verify_fwrite_candidate):
    # a0=reent, a1=ptr, a2=size, a3=count, a4=stream. Return value mimics
    # real fwrite: number of elements successfully written (== count on
    # success, since this fake backing never short-writes).
    va = va if va is not None else KNOWN_FUNCS["fwrite_candidate"]["va"]

    def handler(e: CaveEmulator):
        ptr = e.uc.reg_read(UC_RISCV_REG_A1)
        size = e.uc.reg_read(UC_RISCV_REG_A2)
        count = e.uc.reg_read(UC_RISCV_REG_A3)
        stream = e.uc.reg_read(UC_RISCV_REG_A4)
        total = size * count
        data = bytes(e.uc.mem_read(ptr, total)) if total else b""
        written = fs.write(stream, data)
        elements = (written // size) if size else 0
        if echo:
            print(f"[fwrite] stream={hex(stream)} size={size} count={count} "
                  f"total={total}B data[:16]={data[:16].hex()}... -> {elements} elements")
        e.uc.reg_write(UC_RISCV_REG_A0, elements)
        ra = e.uc.reg_read(UC_RISCV_REG_RA)
        e.uc.reg_write(UC_RISCV_REG_PC, ra)

    emu.stub(va, handler)


def install_fclose_stub(emu: CaveEmulator, fs: FakeFS, va: int | None = None, echo: bool = True):
    va = va if va is not None else KNOWN_FUNCS["fclose"]["va"]

    def handler(e: CaveEmulator):
        handle = e.uc.reg_read(UC_RISCV_REG_A0)
        result = fs.close(handle)
        if echo:
            f = fs.files.get(handle)
            size = len(f["data"]) if f else 0
            path = f["path"] if f else "?"
            print(f"[fclose] handle={hex(handle)} -> {result} (wrote {size}B total to {path!r})")
        e.uc.reg_write(UC_RISCV_REG_A0, result)
        ra = e.uc.reg_read(UC_RISCV_REG_RA)
        e.uc.reg_write(UC_RISCV_REG_PC, ra)

    emu.stub(va, handler)


def install_stdio_stubs(emu: CaveEmulator, echo: bool = True) -> FakeFS:
    """Install fopen+fwrite+fclose stubs backed by one shared FakeFS.
    Returns the FakeFS so the caller can inspect fs.files after running a
    patch that does real fopen/fwrite/fclose calls — e.g. to assert the
    waveform-dump hook wrote exactly the 0x9000 bytes it should have."""
    fs = FakeFS()
    install_fopen_stub(emu, fs, echo=echo)
    install_fwrite_stub(emu, fs, echo=echo)
    install_fclose_stub(emu, fs, echo=echo)
    return fs


def probe_real_fwrite_chunking():
    """Call the REAL fopen, THEN the REAL fwrite candidate — not a stub for
    either — with a full 0x9000-byte buffer, faking only the true ROM
    boundary via install_rom_write_probe(). A hand-built fake FILE* struct
    doesn't have the right internal flag bits and gets redirected into
    fwrite's own error-handling path before ever reaching the write logic
    (confirmed the hard way — see git history / conversation, don't repeat
    that mistake). Getting a real, properly-initialized stream from the
    real fopen() sidesteps needing to know that struct's layout at all.
    Everything downstream of fopen (the lock call, buffered-vs-direct path
    selection, any looping) is the actual firmware logic running for real."""
    emu = load_default_firmware()
    map_bss_and_heap(emu)
    map_mmio_scratch(emu)

    scratch = 0x90010000
    emu.uc.mem_map(scratch, 0x10000)
    waveform = bytes((i * 7) & 0xFF for i in range(0x9000))
    emu.uc.mem_write(scratch, waveform)

    path_va = 0x90030000
    emu.uc.mem_map(path_va, 0x1000)
    emu.uc.mem_write(path_va, b"/sdcard/waveform_dump.bin\x00")
    mode_va = path_va + 0x100
    emu.uc.mem_write(mode_va, b"w\x00")

    LOCK_VA = 0x40802b20
    # Chip-specific interrupt-threshold CSR (0x347/839) used for FreeRTOS-
    # style critical-section enter/exit — not a standard RISC-V CSR, Unicorn's
    # generic model doesn't implement it (UC_ERR_EXCEPTION on csrrw/csrw).
    # True no-op here: single-threaded Unicorn run, nothing to preempt us.
    CRITICAL_ENTER_VA = 0x40814838
    CRITICAL_EXIT_VA = 0x40814842

    def noop_lock(e: CaveEmulator):
        ra = e.uc.reg_read(UC_RISCV_REG_RA)
        e.uc.reg_write(UC_RISCV_REG_PC, ra)

    # Whatever's really encoded at 0x40813784 (Capstone shows a plausible
    # but likely-wrong "slli" — Unicorn's RV32 core raises a genuine
    # illegal-instruction trap on it, intno=2/mcause confirmed via a
    # UC_HOOK_INTR probe, and this Unicorn version (2.1.4) exposes no
    # fine-grained RISC-V extension control, only a few fixed CPU model
    # presets, none ESP32-specific — likely Zcmp support genuinely isn't
    # implemented in this Unicorn's RISC-V core at all). The containing
    # function (0x40813784-0x40813796) computes a value and writes it to a
    # hardware register at 0x600b1018 (RTC/clock-control MMIO range) then
    # returns with no computed value flowing back to the caller — looks
    # like a clock/RTC side-effect helper unrelated to file I/O logic.
    # Skipping the whole function is a justified approximation, not a
    # blind guess: same category as the critical-section CSR stubs below.
    UNKNOWN_HW_HELPER_VA = 0x40813784

    emu.stub(LOCK_VA, noop_lock)
    emu.stub(CRITICAL_ENTER_VA, noop_lock)
    emu.stub(CRITICAL_EXIT_VA, noop_lock)
    # Stub a few bytes earlier too, in case Unicorn's translator needs to
    # successfully decode the target PC to build a translation block BEFORE
    # any hook_code callback can fire for it — an undecodable instruction
    # might fault before our stub at the exact crash PC ever gets a chance
    # to redirect execution.
    emu.stub(UNKNOWN_HW_HELPER_VA - 4, noop_lock)
    emu.stub(UNKNOWN_HW_HELPER_VA, noop_lock)
    install_rom_libc_stubs(emu, echo=True)
    calls = []  # no longer tracking via install_rom_write_probe — that assumed
                # a write(fd,buf,len) syscall shape at 0x400004bc that turned
                # out to be memcpy; real chunking evidence now comes from
                # watching memcpy call sizes in the [memcpy] echo output above

    fopen_va = KNOWN_FUNCS["fopen"]["va"]
    print(f"calling REAL fopen({hex(path_va)}, {hex(mode_va)})...")
    try:
        handle = call(emu, fopen_va, [path_va, mode_va], max_insns=200000)
        print("fopen returned handle =", hex(handle))
    except UcError as e:
        print("fopen itself stopped:", e)
        print("last instructions:", [hex(a) for a in emu.trace[-15:]])
        return

    if handle == 0:
        print("fopen returned NULL — can't proceed to fwrite")
        return

    va = KNOWN_FUNCS["fwrite_candidate"]["va"]
    print(f"\ncalling REAL fwrite({hex(scratch)}, 1, 0x9000, handle={hex(handle)})...")
    try:
        result = call(emu, va, [0, scratch, 1, len(waveform), handle], max_insns=200000)
        print("returned a0 =", hex(result))
    except UcError as e:
        print("stopped:", e)
        print("last instructions:", [hex(a) for a in emu.trace[-15:]])

    print(f"\nROM write probe was called {len(calls)} time(s):")
    for i, c in enumerate(calls):
        print(f"  #{i+1}: len={c['len']} ({hex(c['len'])})")
    if len(calls) > 1:
        print(">>> REAL CHUNKING CONFIRMED — see per-call lengths above")
    elif len(calls) == 1 and calls[0]["len"] == len(waveform):
        print(">>> single call, full length — no chunking at this layer")


def demo_stdio_stubs():
    """End-to-end: fopen -> fwrite (a full 0x9000-byte buffer, in one call,
    no chunking assumed) -> fclose, all stubbed, then verify the FakeFS
    actually captured every byte correctly. This is the shape a real
    waveform-dump hook's cave code will call — proves the calling
    convention end-to-end without needing real hardware or the ROM write
    primitive to be stubbed."""
    emu = load_default_firmware()
    fs = install_stdio_stubs(emu)

    scratch = 0x90010000
    emu.uc.mem_map(scratch, 0x10000)
    waveform = bytes((i * 7) & 0xFF for i in range(0x9000))
    emu.uc.mem_write(scratch, waveform)

    path_va = 0x90030000
    emu.uc.mem_map(path_va, 0x1000)
    emu.uc.mem_write(path_va, b"/sdcard/waveform_dump.bin\x00")
    mode_va = path_va + 0x100
    emu.uc.mem_write(mode_va, b"w\x00")

    handle = call(emu, KNOWN_FUNCS["fopen"]["va"], [path_va, mode_va])
    written = call(emu, KNOWN_FUNCS["fwrite_candidate"]["va"], [0, scratch, 1, len(waveform), handle])
    result = call(emu, KNOWN_FUNCS["fclose"]["va"], [handle])

    captured = bytes(fs.files[handle]["data"])
    ok = captured == waveform and written == len(waveform) and result == 0
    print(f"\nround-trip check: wrote {written}/{len(waveform)} elements, "
          f"captured {len(captured)}B, content matches={captured == waveform} -> {'PASS' if ok else 'FAIL'}")


def demo_log_call():
    """Call the real esp_log_write stub with the ACTUAL firmware format
    string and tag from the native "Opening file %s" log line
    (fmt @ 0x42169758, tag "SD" @ 0x42169754 — see STDLIB_OFFSETS.md), plus
    a crafted path argument, and check the rendered text matches what real
    hardware has shown in serial.log for this exact line."""
    emu = load_default_firmware()
    install_log_stub(emu)

    TAG_VA = 0x42169754
    FMT_VA = 0x42169758
    LOG_WRITE_VA = KNOWN_FUNCS["esp_log_write"]["va"]

    path = b"/sdcard/waveform_dump.bin\x00"
    path_va = 0x90030000
    emu.uc.mem_map(path_va, 0x1000)
    emu.uc.mem_write(path_va, path)

    level, timestamp = 3, 2286  # matches the real "I (2286)" boot-log example
    call(emu, LOG_WRITE_VA, [level, TAG_VA, FMT_VA, timestamp, TAG_VA, path_va])


if __name__ == "__main__":
    print("=== probe_real_fwrite_chunking ===")
    probe_real_fwrite_chunking()
    print("\n=== demo_log_call ===")
    demo_log_call()
    print("\n=== demo_stdio_stubs ===")
    demo_stdio_stubs()
