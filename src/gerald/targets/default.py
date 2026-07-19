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

# Heap allocators that hang / return NULL without cold-boot region tables.
MALLOC_VAS = (
    0x408149e4,  # single-arg (a0=size) -> pointer
    0x408005b0,  # heap_caps-shaped; only a0=size honored by our stub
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
    "log_timestamp": dict(va=0x408191bc, args=(), verified="hardware"),
    "opendir": dict(va=0x4200b4c8, args=("path_ptr",), verified="hardware"),
    "readdir": dict(va=0x4200b530, args=("dir_handle",), verified="hardware"),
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
