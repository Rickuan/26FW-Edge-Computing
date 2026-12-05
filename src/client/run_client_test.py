"""Unit and integration tests for M3 (plain_tls) and M4 (he) client runner."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.numpy import save_file

from src.client.run_client import run_experiment
from src.edge.server import create_app


def _write_synthetic_artifacts(directory: Path) -> tuple[Path, Path, Path]:
    """Create synthetic safetensors weights, .sha256, and small test subset."""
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

    images = torch.from_numpy(rng.uniform(-1.0, 1.0, size=(5, 1, 28, 28)).astype(np.float32))
    labels = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
    subset_path = directory / "test_subset.pt"
    torch.save({"images": images, "labels": labels, "indices": [0, 1, 2, 3, 4], "seed": 42}, subset_path)
    return weights_path, sha_path, subset_path


def _assert_schema_complete(data: dict, expected_mode: str, expected_samples: int) -> None:
    """Validate top-level and nested keys against BLUEPRINTv2 Section 3.4."""
    assert data["mode"] == expected_mode
    assert data["dataset"]["num_samples"] == expected_samples
    assert data["dataset"]["seed"] == 42

    for key in (
        "top1_accuracy",
        "argmax_match_rate_vs_plain_poly",
        "max_abs_logit_diff",
        "mean_abs_logit_diff",
    ):
        assert key in data["metrics"]

    for key in (
        "end_to_end_mean",
        "end_to_end_p95",
        "client_encrypt_mean",
        "network_roundtrip_mean",
        "edge_infer_mean",
        "client_decrypt_mean",
    ):
        assert data["latency_ms"][key] >= 0.0

    for key in (
        "public_context_once",
        "uplink_payload_per_sample",
        "downlink_payload_per_sample",
    ):
        assert isinstance(data["communication_bytes"][key], int)

    for key in ("python_version", "cpu_model", "git_commit"):
        assert isinstance(data["environment"][key], str) and data["environment"][key]


def test_plain_tls_end_to_end_schema(tmp_path: Path) -> None:
    weights_path, sha_path, subset_path = _write_synthetic_artifacts(tmp_path)
    out_dir = tmp_path / "results"
    app = create_app(weights_path=weights_path, sha256_path=sha_path)

    with TestClient(app) as tc:
        result = run_experiment(
            mode="plain_tls",
            url="http://testserver",
            subset_path=subset_path,
            poly_weights=weights_path,
            output_dir=out_dir,
            limit=3,
            http_client=tc,
        )

    _assert_schema_complete(result, expected_mode="plain_tls", expected_samples=3)
    assert result["ckks_params"] is None
    assert result["latency_ms"]["client_encrypt_mean"] == 0.0
    assert result["latency_ms"]["client_decrypt_mean"] == 0.0
    assert result["communication_bytes"]["public_context_once"] == 0
    assert result["communication_bytes"]["uplink_payload_per_sample"] > 0
    assert result["communication_bytes"]["downlink_payload_per_sample"] > 0
    assert result["metrics"]["argmax_match_rate_vs_plain_poly"] == 1.0
    assert result["metrics"]["max_abs_logit_diff"] < 1e-5

    out_file = out_dir / "plain_tls_subset100_limit3.json"
    assert out_file.is_file()
    assert json.loads(out_file.read_text(encoding="utf-8"))["experiment_id"] == result["experiment_id"]


def test_he_end_to_end_schema_and_bytes(tmp_path: Path) -> None:
    weights_path, sha_path, subset_path = _write_synthetic_artifacts(tmp_path)
    out_dir = tmp_path / "results"
    app = create_app(weights_path=weights_path, sha256_path=sha_path)

    with TestClient(app) as tc:
        result = run_experiment(
            mode="he",
            url="http://testserver",
            subset_path=subset_path,
            poly_weights=weights_path,
            output_dir=out_dir,
            limit=2,
            http_client=tc,
        )

    _assert_schema_complete(result, expected_mode="he", expected_samples=2)
    assert result["ckks_params"] == {
        "poly_modulus_degree": 8192,
        "coeff_mod_bit_sizes": [31, 26, 26, 26, 26, 26, 26, 31],
        "global_scale_bits": 26,
    }
    assert result["communication_bytes"]["public_context_once"] > 0
    assert result["communication_bytes"]["uplink_payload_per_sample"] > 0
    assert result["communication_bytes"]["downlink_payload_per_sample"] > 0
    assert result["latency_ms"]["client_encrypt_mean"] > 0.0
    assert result["latency_ms"]["edge_infer_mean"] > 0.0
    assert result["latency_ms"]["client_decrypt_mean"] > 0.0
    assert result["metrics"]["argmax_match_rate_vs_plain_poly"] == 1.0
    assert result["metrics"]["max_abs_logit_diff"] < 0.1
    assert (out_dir / "he_cfg8192_subset100_limit2.json").is_file()


def test_aborts_on_http_error(tmp_path: Path) -> None:
    weights_path, _, subset_path = _write_synthetic_artifacts(tmp_path)
    digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    out_dir = tmp_path / "results"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={"status": "ok", "model_sha256": digest, "context_loaded": False},
            )
        if request.url.path == "/session":
            return httpx.Response(200, json={"session_id": "s-1"})
        return httpx.Response(404, json={"detail": "Session not found"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RuntimeError, match="HTTP 404"):
            run_experiment(
                mode="he",
                url="http://mockserver",
                subset_path=subset_path,
                poly_weights=weights_path,
                output_dir=out_dir,
                limit=1,
                http_client=client,
            )

    assert not out_dir.exists()


def test_aborts_on_sha256_mismatch(tmp_path: Path) -> None:
    weights_path, _, subset_path = _write_synthetic_artifacts(tmp_path)
    out_dir = tmp_path / "results"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"status": "ok", "model_sha256": "0" * 64, "context_loaded": False},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            run_experiment(
                mode="plain_tls",
                url="http://mockserver",
                subset_path=subset_path,
                poly_weights=weights_path,
                output_dir=out_dir,
                limit=1,
                http_client=client,
            )

    assert not out_dir.exists()
