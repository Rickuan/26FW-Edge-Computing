"""Unit tests for src/he/client_crypto.py."""

from __future__ import annotations

import numpy as np
import pytest
import tenseal as ts
import torch

from src.he.client_crypto import CKKSContextManager
from src.he.codec import pack_ciphertexts


@pytest.fixture(scope="module")
def ckks_manager() -> CKKSContextManager:
    return CKKSContextManager()


def test_public_context_has_no_secret_key(ckks_manager: CKKSContextManager) -> None:
    pub_bytes = ckks_manager.export_public_context_bytes()
    assert len(pub_bytes) > 0
    pub_ctx = ts.context_from(pub_bytes)
    assert pub_ctx.is_private() is False


def test_client_retains_secret_key_after_export(ckks_manager: CKKSContextManager) -> None:
    _ = ckks_manager.export_public_context_bytes()
    assert ckks_manager._ctx.is_private() is True


def test_encrypt_image_shape_and_windows_nb(ckks_manager: CKKSContextManager) -> None:
    img_tensor = torch.linspace(-1.0, 1.0, 28 * 28).reshape(1, 28, 28)
    ct_bytes, windows_nb = ckks_manager.encrypt_image(img_tensor)
    assert windows_nb == 64
    assert isinstance(ct_bytes, bytes) and len(ct_bytes) > 0

    img_2d = np.zeros((28, 28), dtype=np.float32)
    ct_bytes_2d, windows_nb_2d = ckks_manager.encrypt_image(img_2d)
    assert windows_nb_2d == 64
    assert len(ct_bytes_2d) > 0


@pytest.mark.parametrize(
    "bad_image",
    [
        np.zeros((3, 28, 28), dtype=np.float32),
        np.zeros((28, 27), dtype=np.float32),
        np.full((1, 28, 28), 255.0, dtype=np.float32),
        np.full((1, 28, 28), np.nan, dtype=np.float32),
    ],
)
def test_encrypt_invalid_input_raises(
    ckks_manager: CKKSContextManager,
    bad_image: np.ndarray,
) -> None:
    with pytest.raises(ValueError):
        ckks_manager.encrypt_image(bad_image)


def test_decrypt_logits_roundtrip(ckks_manager: CKKSContextManager) -> None:
    rng = np.random.default_rng(42)
    expected = rng.uniform(-5.0, 5.0, size=26).tolist()
    blobs = [ts.ckks_vector(ckks_manager._ctx, [val]).serialize() for val in expected]
    packed = pack_ciphertexts(blobs)

    actual = ckks_manager.decrypt_logits(packed, num_classes=26)
    assert len(actual) == 26
    assert np.max(np.abs(np.array(actual) - np.array(expected))) < 1e-4
