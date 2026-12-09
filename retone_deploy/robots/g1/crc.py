"""Fast CRC for unitree_hg LowCmd.

unitree_sdk2py ships a native CRC library for Linux only; on macOS it falls back to a pure-Python
bit loop (~8000 iterations, 1.5-3 ms per message).  The Unitree CRC is CRC-32/MPEG-2 (poly 0x04C11DB7,
init 0xFFFFFFFF, no reflection, no final xor) run over the message as little-endian uint32 words,
MSB first.  That equals zlib's (reflected) CRC-32 after a per-byte bit reversal, which is C speed.
`reference_crc` is the SDK's bit loop, kept for the self-test.
"""
from __future__ import annotations

import struct
import zlib

import numpy as np

_REV8 = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.uint8)
HG_LOWCMD_FMT = "<2B2x" + "B3x5fI" * 35 + "5I"      # 1004 bytes: mode_pr, mode_machine, 35 motors, reserve[4], crc
assert struct.calcsize(HG_LOWCMD_FMT) == 1004


def _rev32(x: int) -> int:
    return int(f"{x & 0xFFFFFFFF:032b}"[::-1], 2)


def crc32_words(packed: bytes) -> int:
    """CRC over all little-endian uint32 words of `packed` except the last one (the crc field)."""
    body = np.frombuffer(packed, dtype=np.uint8)[: (len(packed) // 4 - 1) * 4]
    msb_first = body.reshape(-1, 4)[:, ::-1].reshape(-1)          # each word, most significant byte first
    return _rev32(zlib.crc32(_REV8[msb_first].tobytes()) ^ 0xFFFFFFFF)


def reference_crc(packed: bytes) -> int:
    """Bit-serial implementation transcribed from unitree_sdk2py/utils/crc.py (_crc_py)."""
    n = len(packed) // 4 - 1
    words = struct.unpack(f"<{n}I", packed[: n * 4])
    crc = 0xFFFFFFFF
    poly = 0x04C11DB7
    for current in words:
        bit = 1 << 31
        for _ in range(32):
            if crc & 0x80000000:
                crc = ((crc << 1) & 0xFFFFFFFF) ^ poly
            else:
                crc = (crc << 1) & 0xFFFFFFFF
            if current & bit:
                crc ^= poly
            bit >>= 1
    return crc


def pack_hg_lowcmd(mode_pr: int, mode_machine: int, motors, reserve=(0, 0, 0, 0)) -> bytes:
    """motors: iterable of 35 tuples (mode, q, dq, tau, kp, kd, reserve)."""
    flat = [int(mode_pr), int(mode_machine)]
    for m in motors:
        flat.extend(m)
    flat.extend(reserve)
    flat.append(0)
    return struct.pack(HG_LOWCMD_FMT, *flat)


def lowcmd_crc(cmd) -> int:
    """CRC of a unitree_hg LowCmd_ message object (same field order as the SDK)."""
    motors = [(m.mode, m.q, m.dq, m.tau, m.kp, m.kd, m.reserve) for m in cmd.motor_cmd]
    return crc32_words(pack_hg_lowcmd(cmd.mode_pr, cmd.mode_machine, motors, cmd.reserve))
