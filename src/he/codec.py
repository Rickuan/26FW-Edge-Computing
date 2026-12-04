"""Shared CKKS configuration and serialization/Base64 helpers for Track B & C."""

from __future__ import annotations

import base64
import binascii
import struct
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CKKSConfig:
    """CKKS parameters matching BLUEPRINTv2.md Section 3.2."""

    poly_modulus_degree: int = 8192
    coeff_mod_bit_sizes: list[int] = field(
        default_factory=lambda: [31, 26, 26, 26, 26, 26, 26, 31]
    )
    global_scale_bits: int = 26


DEFAULT_CKKS_CONFIG = CKKSConfig()


def pack_ciphertexts(blobs: list[bytes]) -> bytes:
    """Pack multiple serialized ciphertexts into one length-prefixed byte buffer."""
    if not blobs:
        raise ValueError("blobs must not be empty")
    parts = [struct.pack("<I", len(blobs))]
    for blob in blobs:
        parts.append(struct.pack("<I", len(blob)))
        parts.append(blob)
    return b"".join(parts)


def unpack_ciphertexts(payload: bytes) -> list[bytes]:
    """Unpack a length-prefixed byte buffer into individual ciphertext blobs."""
    if len(payload) < 4:
        raise ValueError("payload too short to contain header")
    (count,) = struct.unpack_from("<I", payload, 0)
    offset = 4
    blobs: list[bytes] = []
    for _ in range(count):
        if offset + 4 > len(payload):
            raise ValueError("truncated ciphertext length header")
        (size,) = struct.unpack_from("<I", payload, offset)
        offset += 4
        if offset + size > len(payload):
            raise ValueError("truncated ciphertext payload")
        blobs.append(payload[offset : offset + size])
        offset += size
    if offset != len(payload):
        raise ValueError("unexpected trailing bytes in ciphertext payload")
    return blobs


def encode_b64(data: bytes) -> str:
    """Encode raw bytes as an ASCII Base64 string for HTTP/JSON transport."""
    return base64.b64encode(data).decode("ascii")


def decode_b64(text: str) -> bytes:
    """Decode a validated Base64 string back into raw bytes."""
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid Base64 payload") from exc
