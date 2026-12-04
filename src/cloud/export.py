"""Safetensors weight export, loading, and SHA-256 verification (Member A).

Conforms to BLUEPRINTv2.md Section 3.1:
- Exports strictly the 6 contract float32 tensors after folding BatchNorm.
- Writes 64-char hex SHA-256 digest to .sha256 for Edge Server verification.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TypeVar

import torch
from safetensors.torch import load_file, save_file

from src.models.cnn import CONTRACT_TENSOR_SPECS, _BaseLetterCNN, fold_batchnorm

ModelT = TypeVar("ModelT", bound=_BaseLetterCNN)


def validate_contract_tensors(tensors: dict[str, torch.Tensor]) -> None:
    """Validate that tensor dict matches BLUEPRINTv2 Section 3.1 contract."""
    actual_keys = set(tensors.keys())
    expected_keys = set(CONTRACT_TENSOR_SPECS.keys())
    if actual_keys != expected_keys:
        raise ValueError(
            f"Contract key mismatch: expected {sorted(expected_keys)}, "
            f"got {sorted(actual_keys)}"
        )
    for key, expected_shape in CONTRACT_TENSOR_SPECS.items():
        tensor = tensors[key]
        if tensor.dtype != torch.float32:
            raise ValueError(f"Tensor '{key}' must be float32, got {tensor.dtype}")
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"Tensor '{key}' shape mismatch: expected {expected_shape}, "
                f"got {tuple(tensor.shape)}"
            )


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute lowercase 64-char SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def export_model_safetensors(
    model: _BaseLetterCNN,
    output_path: str | Path,
    sha256_path: str | Path | None = None,
) -> str:
    """Fold BN (if present), export contract safetensors, and return SHA-256."""
    folded = fold_batchnorm(model)
    tensors = {
        key: tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
        for key, tensor in folded.state_dict().items()
    }
    validate_contract_tensors(tensors)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out))

    digest = compute_file_sha256(out)
    if sha256_path is not None:
        hash_file = Path(sha256_path)
        hash_file.parent.mkdir(parents=True, exist_ok=True)
        hash_file.write_text(f"{digest}\n", encoding="utf-8")
    return digest


def verify_model_sha256(
    model_path: str | Path,
    sha256_path: str | Path,
) -> bool:
    """Verify a safetensors file against its stored 64-char SHA-256 hex file."""
    expected = Path(sha256_path).read_text(encoding="utf-8").strip().lower()
    if len(expected) != 64:
        return False
    actual = compute_file_sha256(model_path)
    return actual == expected


def load_model_from_safetensors(
    model_cls: type[ModelT],
    model_path: str | Path,
    device: str | torch.device = "cpu",
) -> ModelT:
    """Load contract safetensors weights into a use_bn=False eval model."""
    tensors = load_file(str(model_path), device="cpu")
    validate_contract_tensors(tensors)
    model = model_cls(use_bn=False)
    model.load_state_dict(tensors, strict=True)
    model.to(device=device)
    model.eval()
    return model
