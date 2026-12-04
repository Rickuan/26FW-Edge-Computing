"""Unit tests for src/cloud/export.py (safetensors export and SHA-256)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from src.cloud.export import (
    compute_file_sha256,
    export_model_safetensors,
    load_model_from_safetensors,
    validate_contract_tensors,
    verify_model_sha256,
)
from src.models.cnn import CONTRACT_TENSOR_SPECS, PolyCNN, ReluCNN


@pytest.mark.parametrize("model_cls", [ReluCNN, PolyCNN])
def test_export_and_reload_roundtrip_matches_bn_model(
    model_cls: type,
    tmp_path: Path,
) -> None:
    torch.manual_seed(42)
    model = model_cls(use_bn=True)
    model.train()
    for _ in range(3):
        _ = model(torch.randn(16, 1, 28, 28))
    model.eval()

    weights_path = tmp_path / "model.safetensors"
    sha_path = tmp_path / "model.sha256"
    digest = export_model_safetensors(model, weights_path, sha256_path=sha_path)

    assert len(digest) == 64
    assert sha_path.read_text(encoding="utf-8").strip() == digest
    assert verify_model_sha256(weights_path, sha_path)

    raw_tensors = load_file(str(weights_path))
    assert set(raw_tensors.keys()) == set(CONTRACT_TENSOR_SPECS.keys())
    for key, shape in CONTRACT_TENSOR_SPECS.items():
        assert tuple(raw_tensors[key].shape) == shape
        assert raw_tensors[key].dtype == torch.float32

    reloaded = load_model_from_safetensors(model_cls, weights_path)
    x = torch.rand(10, 1, 28, 28) * 2.0 - 1.0
    with torch.no_grad():
        diff = (model(x) - reloaded(x)).abs().max().item()
    assert diff < 1e-5


def test_verify_sha256_detects_tampering(tmp_path: Path) -> None:
    model = PolyCNN(use_bn=False).eval()
    weights_path = tmp_path / "model_poly.safetensors"
    sha_path = tmp_path / "model_poly.sha256"
    export_model_safetensors(model, weights_path, sha256_path=sha_path)

    assert verify_model_sha256(weights_path, sha_path)
    assert compute_file_sha256(weights_path) == sha_path.read_text(encoding="utf-8").strip()

    # Tamper with 1 byte
    data = bytearray(weights_path.read_bytes())
    data[-1] ^= 0xFF
    weights_path.write_bytes(bytes(data))
    assert not verify_model_sha256(weights_path, sha_path)


def test_validate_contract_tensors_rejects_bad_keys_or_dtype() -> None:
    model = PolyCNN(use_bn=False)
    tensors = dict(model.state_dict())

    bad_dtype = dict(tensors)
    bad_dtype["conv1.weight"] = bad_dtype["conv1.weight"].to(torch.float64)
    with pytest.raises(ValueError, match="float32"):
        validate_contract_tensors(bad_dtype)

    extra_key = dict(tensors)
    extra_key["bn1.weight"] = torch.ones(4)
    with pytest.raises(ValueError, match="Contract key mismatch"):
        validate_contract_tensors(extra_key)
