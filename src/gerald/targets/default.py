"""Default firmware target profile — addresses for the blob under study.

These are NOT gerald core; they are one map of one image. Other firmwares
get their own module under `gerald.targets`.
"""
from __future__ import annotations

# Real gp for mid-stream starts (never left at 0).
GP_VALUE = 0x40821584

# Recognized idle terminus — strace stops here rather than spinning.
IDLE_TERMINUS_VA = 0x4080e48a

SENTINEL = 0x9f000000

# Addresses with no faithful device semantics under Unicorn. kind drives
# CaptureSpec handling (see capture_spec.py):
#   heap  → HeapAllocator bump stub; coverage gap (ptr is fiction)
#   rtos/lock/hw → void stubs; coverage gap on fire
PERMANENT_STUBS: dict[int, dict] = {
    0x408149e4: dict(
        reason="heap allocator; hangs without cold-boot heap tables",
        kind="heap",
    ),
    0x408005b0: dict(
        reason="heap_caps allocator; same limitation",
        kind="heap",
    ),
    0x40813ef0: dict(reason="FreeRTOS list helper, no-op stub", kind="rtos"),
    0x40814cd8: dict(reason="FreeRTOS list helper, no-op stub", kind="rtos"),
    0x40802b20: dict(reason="lock primitive; single-threaded emu", kind="lock"),
    0x40814838: dict(
        reason="critical-section enter (CLIC CSR unsupported)",
        kind="lock",
    ),
    0x40814842: dict(
        reason="critical-section exit (CLIC CSR unsupported)",
        kind="lock",
    ),
    0x40813784: dict(
        reason="unknown HW helper, illegal-instruction in Unicorn",
        kind="hw",
    ),
}

# Heap allocator entry points (subset of PERMANENT_STUBS).
MALLOC_VAS = tuple(
    va for va, info in PERMANENT_STUBS.items() if info["kind"] == "heap"
)

# Documented, REAL (mapped) app functions — VAs from hardware-verified work.
KNOWN_FUNCS = {
    "fopen": dict(va=0x4213d136, args=("path_ptr", "mode_ptr"), verified="hardware"),
    "fclose": dict(va=0x4213cbec, args=("handle",), verified="hardware"),
    "fputs": dict(
        va=0x4213d156,
        args=("handle", "content_ptr"),
        verified="hardware",
        note="NUL-terminated string only; arg order is (handle, content)",
    ),
    "fwrite_candidate": dict(
        va=0x4213d18e,
        args=("reent?", "ptr", "size", "count", "stream"),
        verified="disasm",
    ),
    "esp_log_write": dict(
        va=0x408190aa,
        args=("level", "tag_ptr", "fmt_ptr", "timestamp", "..."),
        verified="hardware",
    ),
    # FreeRTOS / ESP-IDF task spawn. Roadmap queues pxTaskCode from a0 when
    # a walked creator calls these with a known code pointer.
    "xTaskCreatePinnedToCore": dict(
        va=0x40816732,
        args=(
            "pxTaskCode", "pcName", "uxStackDepth", "pvParameters",
            "uxPriority", "pxCreatedTask", "xCoreID",
        ),
        verified="disasm",
        spawn_code_arg="a0",
        note="spawn API; pxTaskCode in a0 (OS invokes; not a normal call edge)",
    ),
    "xTaskCreate": dict(
        va=0x408167c2,
        args=(
            "pxTaskCode", "pcName", "uxStackDepth", "pvParameters",
            "uxPriority", "pxCreatedTask", "xCoreID", "...",
        ),
        verified="disasm",
        spawn_code_arg="a0",
        note="spawn API; pxTaskCode in a0 (OS invokes; not a normal call edge)",
    ),
    "log_timestamp": dict(va=0x408191bc, args=(), verified="hardware"),
    "opendir": dict(va=0x4200b4c8, args=("path_ptr",), verified="hardware"),
    "readdir": dict(va=0x4200b530, args=("dir_handle",), verified="hardware"),
    # ESP-IDF main task body (log tag main_task). Useful roadmap entry for
    # discovering app task spawns via normal call edges.
    "main_task": dict(
        va=0x4215207c,
        args=(),
        verified="disasm",
        note="preferred roadmap entry to discover app task spawns",
    ),
    "fileload_task": dict(
        va=0x4201a19c,
        args=("pvParameters",),
        verified="disasm",
        note="task body; name string fileload_task / log tag FILELOAD",
    ),
    # fileload_task post-validation dispatch (large -0x450 frame, a0=task struct).
    # Task-type key at struct+0x494; play uses 4.
    "fileload_dispatch": dict(
        va=0x42025eaa,
        args=("task_struct_ptr",),
        verified="disasm",
        note="reads task type at +0x494; play=4",
    ),
    "fileload_validate": dict(
        va=0x4201c7b8,
        args=("task_struct_ptr?",),
        verified="disasm",
        note="checksum/size gate stubbed to 0 (success) in behavioral traces",
    ),
    # MQTT play JSON → BSS fileload msg (0x408271e0, size 0x4c8).
    # data.host → +0x2c (64B), data.port → +0x28, data.imgs[0].imgurl → +0x6c (0x400).
    "play_parse": dict(
        va=0x42016166,
        args=("cJSON_root",),
        verified="disasm",
        note="fills fileload_msg_bss; type byte +7 = 4",
    ),
    "fileload_ctor": dict(
        va=0x4201a0ee,
        args=("msg_ptr",),
        verified="disasm",
        note="memcpy host/port/imgurl from msg into download-task at sp+8",
    ),
}

# Working buffer filled by play_parse; mirrored to 0x40826850 before queue.
FILELOAD_MSG_BSS = 0x408271e0
FILELOAD_MSG_SIZE = 0x4c8

# On-device DRAM that exists at runtime but has no bytes in firmware.bin:
# .bss is zeroed by crt0 and never stored in the flash image. Last loaded
# IRAM/DRAM segment ends at 0x40825180; this window matches
# stdlib.map_bss_and_heap and covers FILELOAD_MSG_BSS plus scratch buffers.
BSS_REGION_START = 0x40825180
BSS_REGION_SIZE = 0x40000
# Capturable runtime RAM outside image segments — CaptureSpec unions these
# with firmware.bin segments when classifying MemRange vs CoverageGap.
DEVICE_RAM_RANGES: tuple[tuple[int, int], ...] = (
    (BSS_REGION_START, BSS_REGION_START + BSS_REGION_SIZE),
)

# Signatures for strace's observe-only hook (typed args, real body runs).
KNOWN_FUNC_SIGNATURES = {
    "fopen": dict(va=KNOWN_FUNCS["fopen"]["va"], args=["cstr", "cstr"]),
    "fclose": dict(va=KNOWN_FUNCS["fclose"]["va"], args=["ptr"]),
    "fputs": dict(va=KNOWN_FUNCS["fputs"]["va"], args=["ptr", "cstr"]),
    "opendir": dict(va=KNOWN_FUNCS["opendir"]["va"], args=["cstr"]),
    "readdir": dict(va=KNOWN_FUNCS["readdir"]["va"], args=["ptr"]),
}

CHIP = "esp32c5"
DEFAULT_FIRMWARE = "firmware.bin"

# VA -> symbolic name for display (F160(esp_log_write), …).
_KNOWN_BY_VA: dict[int, str] = {info["va"]: name for name, info in KNOWN_FUNCS.items()}


def known_name_for_va(addr: int) -> str | None:
    """Return the profile name for an app VA, if any."""
    return _KNOWN_BY_VA.get(addr & 0xFFFFFFFF)


def known_vas() -> dict[int, str]:
    """All profile-known function VAs (copy)."""
    return dict(_KNOWN_BY_VA)
