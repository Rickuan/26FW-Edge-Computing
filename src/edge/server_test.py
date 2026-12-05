"""Unit tests for Edge Server startup validation, /health, /session, and /infer/plain."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import tenseal as ts
import torch
from fastapi.testclient import TestClient
from safetensors.numpy import save_file

from src.edge.server import create_app
from src.he.client_crypto import CKKSContextManager
from src.he.codec import DEFAULT_CKKS_CONFIG, decode_b64, encode_b64
from src.models.cnn import PolyCNN


def _write_synthetic_weights(directory: Path) -> tuple[Path, Path, str]:
    """Create valid contract safetensors weights and matching .sha256 file."""
    rng = np.random.default_rng(42)
    tensors = {
        "conv1.weight": (rng.standard_normal((4, 1, 7, 7)) * 0.05).astype(np.float32),
        "conv1.bias": np.zeros((4,), dtype=np.float32),
        "fc1.weight": (rng.standard_normal((64, 256)) * 0.05).astype(np.float32),
        "fc1.bias": np.zeros((64,), dtype=np.float32),
        "fc2.weight": (rng.standard_normal((26, 64)) * 0.05).astype(np.float32),
        "fc2.bias": np.linspace(-0.5, 0.5, 26, dtype=np.float32),
    }
    weights_path = directory / "model_poly.safetensors"
    save_file(tensors, str(weights_path))
    digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    sha_path = directory / "model_poly.sha256"
    sha_path.write_text(digest, encoding="utf-8")
    return weights_path, sha_path, digest


def _make_small_ckks_context() -> ts.Context:
    """Create a lightweight CKKS context for fast /session security tests."""
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=4096,
        coeff_mod_bit_sizes=[30, 20, 30],
    )
    ctx.global_scale = 2**20
    return ctx


def test_startup_rejects_sha256_mismatch(tmp_path: Path) -> None:
    weights_path, sha_path, _ = _write_synthetic_weights(tmp_path)
    sha_path.write_text("0" * 64, encoding="utf-8")

    app = create_app(weights_path=weights_path, sha256_path=sha_path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        with TestClient(app):
            pass


def test_startup_rejects_missing_sha256_file(tmp_path: Path) -> None:
    weights_path, sha_path, _ = _write_synthetic_weights(tmp_path)
    sha_path.unlink()

    app = create_app(weights_path=weights_path, sha256_path=sha_path)
    with pytest.raises(FileNotFoundError):
        with TestClient(app):
            pass


def test_health_endpoint_reports_sha256_and_session_state(tmp_path: Path) -> None:
    weights_path, sha_path, expected_digest = _write_synthetic_weights(tmp_path)
    pub_b64 = encode_b64(_make_small_ckks_context().serialize(save_secret_key=False))

    app = create_app(weights_path=weights_path, sha256_path=sha_path)
    with TestClient(app) as client:
        res_before = client.get("/health")
        assert res_before.status_code == 200
        assert res_before.json() == {
            "status": "ok",
            "model_sha256": expected_digest,
            "context_loaded": False,
        }

        reg = client.post("/session", json={"public_context": pub_b64})
        assert reg.status_code == 200
        assert reg.json()["session_id"]

        res_after = client.get("/health")
        assert res_after.status_code == 200
        assert res_after.json()["context_loaded"] is True


def test_session_rejects_private_context_with_403(tmp_path: Path) -> None:
    weights_path, sha_path, _ = _write_synthetic_weights(tmp_path)
    priv_b64 = encode_b64(_make_small_ckks_context().serialize(save_secret_key=True))

    app = create_app(weights_path=weights_path, sha256_path=sha_path)
    with TestClient(app) as client:
        res = client.post("/session", json={"public_context": priv_b64})
        assert res.status_code == 403
        assert "secret key" in res.json()["detail"].lower()
        assert client.get("/health").json()["context_loaded"] is False


def test_session_accepts_alias_and_rejects_invalid_payloads(tmp_path: Path) -> None:
    weights_path, sha_path, _ = _write_synthetic_weights(tmp_path)
    pub_b64 = encode_b64(_make_small_ckks_context().serialize(save_secret_key=False))

    app = create_app(weights_path=weights_path, sha256_path=sha_path)
    with TestClient(app) as client:
        res_alias = client.post("/session", json={"public_context_b64": pub_b64})
        assert res_alias.status_code == 200
        assert len(res_alias.json()["session_id"]) > 0

        bad_b64 = client.post("/session", json={"public_context": "not!valid!b64"})
        assert bad_b64.status_code == 400

        bad_ctx = client.post("/session", json={"public_context": encode_b64(b"corrupt-bytes")})
        assert bad_ctx.status_code == 400


def test_session_lru_eviction(tmp_path: Path) -> None:
    weights_path, sha_path, _ = _write_synthetic_weights(tmp_path)
    pub_b64 = encode_b64(_make_small_ckks_context().serialize(save_secret_key=False))

    app = create_app(weights_path=weights_path, sha256_path=sha_path, max_sessions=2)
    with TestClient(app) as client:
        s1 = client.post("/session", json={"public_context": pub_b64}).json()["session_id"]
        s2 = client.post("/session", json={"public_context": pub_b64}).json()["session_id"]
        s3 = client.post("/session", json={"public_context": pub_b64}).json()["session_id"]

        assert list(app.state.sessions.keys()) == [s2, s3]
        assert s1 not in app.state.sessions


def test_infer_plain_matches_pytorch_reference_and_validates_input(tmp_path: Path) -> None:
    weights_path, sha_path, _ = _write_synthetic_weights(tmp_path)
    from safetensors.torch import load_file as load_torch_file

    ref_model = PolyCNN(use_bn=False)
    ref_model.load_state_dict(load_torch_file(str(weights_path)))
    ref_model.eval()

    rng = np.random.default_rng(7)
    img = rng.uniform(-1.0, 1.0, size=(28, 28)).astype(np.float32)
    with torch.no_grad():
        expected_logits = ref_model(torch.from_numpy(img).unsqueeze(0).unsqueeze(0)).squeeze(0).numpy()

    app = create_app(weights_path=weights_path, sha256_path=sha_path)
    with TestClient(app) as client:
        res_2d = client.post("/infer/plain", json={"image_list": img.tolist()})
        assert res_2d.status_code == 200
        body = res_2d.json()
        assert body["edge_compute_ms"] > 0.0
        assert len(body["logits"]) == 26
        max_diff = float(np.max(np.abs(np.asarray(body["logits"]) - expected_logits)))
        assert max_diff < 1e-5

        res_3d = client.post("/infer/plain", json={"image_list": [img.tolist()]})
        assert res_3d.status_code == 200
        assert np.allclose(res_3d.json()["logits"], body["logits"], atol=1e-6)

        bad_shape = client.post("/infer/plain", json={"image_list": [[0.0] * 10]})
        assert bad_shape.status_code == 422

        out_of_range = client.post(
            "/infer/plain",
            json={"image_list": np.full((28, 28), 2.5, dtype=np.float32).tolist()},
        )
        assert out_of_range.status_code == 422


def test_infer_he_unknown_session_returns_404(tmp_path: Path) -> None:
    weights_path, sha_path, _ = _write_synthetic_weights(tmp_path)

    app = create_app(weights_path=weights_path, sha256_path=sha_path)
    with TestClient(app) as client:
        res = client.post(
            "/infer/he",
            json={
                "session_id": "non-existent-session",
                "ciphertext_b64": encode_b64(b"dummy"),
                "windows_nb": 64,
            },
        )
        assert res.status_code == 404


def test_infer_he_invalid_payload_returns_400_or_422(tmp_path: Path) -> None:
    weights_path, sha_path, _ = _write_synthetic_weights(tmp_path)
    pub_b64 = encode_b64(_make_small_ckks_context().serialize(save_secret_key=False))

    app = create_app(weights_path=weights_path, sha256_path=sha_path)
    with TestClient(app) as client:
        session_id = client.post("/session", json={"public_context": pub_b64}).json()["session_id"]

        bad_win = client.post(
            "/infer/he",
            json={
                "session_id": session_id,
                "ciphertext_b64": encode_b64(b"dummy"),
                "windows_nb": 0,
            },
        )
        assert bad_win.status_code == 422

        bad_b64 = client.post(
            "/infer/he",
            json={
                "session_id": session_id,
                "ciphertext_b64": "not!valid!b64",
                "windows_nb": 64,
            },
        )
        assert bad_b64.status_code == 400

        bad_ct = client.post(
            "/infer/he",
            json={
                "session_id": session_id,
                "ciphertext_b64": encode_b64(b"corrupt-ciphertext"),
                "windows_nb": 64,
            },
        )
        assert bad_ct.status_code == 400


def test_infer_he_roundtrip_accuracy(tmp_path: Path) -> None:
    weights_path, sha_path, _ = _write_synthetic_weights(tmp_path)
    rng = np.random.default_rng(123)
    img = rng.uniform(-1.0, 1.0, size=(28, 28)).astype(np.float32)

    crypto = CKKSContextManager(DEFAULT_CKKS_CONFIG)
    pub_b64 = encode_b64(crypto.export_public_context_bytes())
    ct_bytes, windows_nb = crypto.encrypt_image(img)
    assert windows_nb == 64

    app = create_app(weights_path=weights_path, sha256_path=sha_path)
    with TestClient(app) as client:
        session_id = client.post("/session", json={"public_context": pub_b64}).json()["session_id"]

        plain_res = client.post("/infer/plain", json={"image_list": img.tolist()})
        assert plain_res.status_code == 200
        plain_logits = np.asarray(plain_res.json()["logits"], dtype=np.float64)

        he_res = client.post(
            "/infer/he",
            json={
                "session_id": session_id,
                "ciphertext_b64": encode_b64(ct_bytes),
                "windows_nb": windows_nb,
            },
        )
        assert he_res.status_code == 200
        he_body = he_res.json()
        assert he_body["edge_compute_ms"] > 0.0

        he_logits = np.asarray(
            crypto.decrypt_logits(decode_b64(he_body["logits_ciphertext_b64"])),
            dtype=np.float64,
        )
        max_diff = float(np.max(np.abs(he_logits - plain_logits)))
        assert max_diff < 0.1
        assert int(np.argmax(he_logits)) == int(np.argmax(plain_logits))
