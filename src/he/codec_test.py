"""Unit tests for src/he/codec.py."""

from __future__ import annotations

import pytest

from src.he.codec import decode_b64, encode_b64, pack_ciphertexts, unpack_ciphertexts


def test_pack_and_unpack_roundtrip() -> None:
    blobs = [b"alpha", b"", b"\x00\xff\x10" * 5]
    packed = pack_ciphertexts(blobs)
    assert unpack_ciphertexts(packed) == blobs


def test_pack_empty_list_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        pack_ciphertexts([])


@pytest.mark.parametrize(
    "bad_payload",
    [
        b"",
        b"\x01\x00\x00",
        b"\x01\x00\x00\x00",
        b"\x01\x00\x00\x00\x05\x00\x00\x00abc",
        pack_ciphertexts([b"ok"]) + b"extra",
    ],
)
def test_unpack_malformed_payload_raises(bad_payload: bytes) -> None:
    with pytest.raises(ValueError):
        unpack_ciphertexts(bad_payload)


def test_base64_roundtrip_and_invalid_raises() -> None:
    raw = b"\x00\x01\xfe\xffhello"
    encoded = encode_b64(raw)
    assert isinstance(encoded, str)
    assert decode_b64(encoded) == raw

    with pytest.raises(ValueError, match="Base64"):
        decode_b64("not-valid-base64!!!")
