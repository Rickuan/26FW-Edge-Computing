"""Unit tests for src/he/edge_inferencer.py."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from src.he.client_crypto import CKKSContextManager
from src.he.edge_inferencer import EncryptedCNNInferencer


def _make_contract_weights(seed: int = 42, scale: float = 0.05) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "conv1.weight": (rng.standard_normal((4, 1, 7, 7)) * scale).astype(np.float32),
        "conv1.bias": (rng.standard_normal((4,)) * scale).astype(np.float32),
        "fc1.weight": (rng.standard_normal((64, 256)) * scale).astype(np.float32),
        "fc1.bias": (rng.standard_normal((64,)) * scale).astype(np.float32),
        "fc2.weight": (rng.standard_normal((26, 64)) * scale).astype(np.float32),
        "fc2.bias": (rng.standard_normal((26,)) * scale).astype(np.float32),
    }


def _plain_poly_numpy(img_2d: np.ndarray, w: dict[str, np.ndarray]) -> np.ndarray:
    """Reference numpy forward pass for 1x28x28 -> conv(7x7, s=3) -> x^2 -> fc1 -> x^2 -> fc2."""
    conv_out = np.zeros((4, 8, 8), dtype=np.float64)
    for c in range(4):
        kernel = w["conv1.weight"][c, 0]
        bias = float(w["conv1.bias"][c])
        for i in range(8):
            for j in range(8):
                patch = img_2d[i * 3 : i * 3 + 7, j * 3 : j * 3 + 7]
                conv_out[c, i, j] = float(np.sum(patch * kernel)) + bias
    a1 = (conv_out.reshape(-1)) ** 2
    fc1 = a1 @ w["fc1.weight"].T + w["fc1.bias"]
    a2 = fc1**2
    return a2 @ w["fc2.weight"].T + w["fc2.bias"]


def test_reject_private_context(tmp_path: Path) -> None:
    weights_path = tmp_path / "model.safetensors"
    save_file(_make_contract_weights(), str(weights_path))
    inferencer = EncryptedCNNInferencer(weights_path)

    mgr = CKKSContextManager()
    private_bytes = mgr._ctx.serialize(save_secret_key=True)
    with pytest.raises(AssertionError, match="secret key"):
        inferencer.load_public_context(private_bytes)

    ct_bytes, windows_nb = mgr.encrypt_image(np.zeros((28, 28), dtype=np.float32))
    with pytest.raises(AssertionError, match="secret key"):
        inferencer.infer(mgr._ctx, ct_bytes, windows_nb)


def test_sha256_verification_and_exposed_digest(tmp_path: Path) -> None:
    weights_path = tmp_path / "model.safetensors"
    save_file(_make_contract_weights(), str(weights_path))
    expected = hashlib.sha256(weights_path.read_bytes()).hexdigest()

    inferencer = EncryptedCNNInferencer(weights_path, expected_sha256=expected)
    assert inferencer.model_sha256 == expected

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        EncryptedCNNInferencer(weights_path, expected_sha256="0" * 64)


def test_missing_weight_key_raises(tmp_path: Path) -> None:
    weights = _make_contract_weights()
    del weights["fc2.bias"]
    weights_path = tmp_path / "missing.safetensors"
    save_file(weights, str(weights_path))

    with pytest.raises(ValueError, match="Missing contract weight keys"):
        EncryptedCNNInferencer(weights_path)


def test_invalid_weight_shape_or_dtype_raises(tmp_path: Path) -> None:
    bad_shape = _make_contract_weights()
    bad_shape["fc1.weight"] = np.zeros((32, 256), dtype=np.float32)
    shape_path = tmp_path / "bad_shape.safetensors"
    save_file(bad_shape, str(shape_path))
    with pytest.raises(ValueError, match="expected shape"):
        EncryptedCNNInferencer(shape_path)

    bad_dtype = _make_contract_weights()
    bad_dtype["conv1.bias"] = bad_dtype["conv1.bias"].astype(np.float64)
    dtype_path = tmp_path / "bad_dtype.safetensors"
    save_file(bad_dtype, str(dtype_path))
    with pytest.raises(ValueError, match="float32"):
        EncryptedCNNInferencer(dtype_path)


def test_edge_infer_end_to_end_with_client_crypto(tmp_path: Path) -> None:
    weights = _make_contract_weights(seed=7)
    weights_path = tmp_path / "model.safetensors"
    save_file(weights, str(weights_path))

    mgr = CKKSContextManager()
    pub_ctx = EncryptedCNNInferencer.load_public_context(mgr.export_public_context_bytes())
    inferencer = EncryptedCNNInferencer(weights_path)

    rng = np.random.default_rng(7)
    img_2d = rng.uniform(-1.0, 1.0, size=(28, 28)).astype(np.float32)
    ct_bytes, windows_nb = mgr.encrypt_image(img_2d)

    out_bytes = inferencer.infer(pub_ctx, ct_bytes, windows_nb)
    he_logits = np.array(mgr.decrypt_logits(out_bytes, num_classes=26))
    plain_logits = _plain_poly_numpy(img_2d, weights)

    assert len(he_logits) == 26
    assert np.max(np.abs(he_logits - plain_logits)) < 0.1
    assert int(np.argmax(he_logits)) == int(np.argmax(plain_logits))
