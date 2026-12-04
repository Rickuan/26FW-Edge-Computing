"""Edge-side CKKS homomorphic CNN inference engine (no secret key, no PyTorch)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import tenseal as ts
from safetensors.numpy import load_file

from src.he.codec import pack_ciphertexts

_CONTRACT_SPECS: dict[str, tuple[int, ...]] = {
    "conv1.weight": (4, 1, 7, 7),
    "conv1.bias": (4,),
    "fc1.weight": (64, 256),
    "fc1.bias": (64,),
    "fc2.weight": (26, 64),
    "fc2.bias": (26,),
}


def _compute_file_sha256(path: Path) -> str:
    """Return lowercase 64-char hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_and_load_weights(weights_path: Path) -> dict[str, np.ndarray]:
    """Load safetensors weights and verify contract keys, float32 dtype, and shapes."""
    tensors = load_file(str(weights_path))
    missing = [key for key in _CONTRACT_SPECS if key not in tensors]
    if missing:
        raise ValueError(f"Missing contract weight keys: {missing}")

    for key, expected_shape in _CONTRACT_SPECS.items():
        arr = tensors[key]
        if arr.dtype != np.float32:
            raise ValueError(f"Weight '{key}' must be float32, got {arr.dtype}")
        if arr.shape != expected_shape:
            raise ValueError(
                f"Weight '{key}' expected shape {expected_shape}, got {arr.shape}"
            )
    return tensors


class EncryptedCNNInferencer:
    """Runs 5-layer x^2 CNN inference over CKKS ciphertexts without a secret key."""

    def __init__(
        self,
        weights_path: str | Path,
        expected_sha256: str | None = None,
    ) -> None:
        path = Path(weights_path)
        self.model_sha256 = _compute_file_sha256(path)
        if expected_sha256 is not None:
            normalized = expected_sha256.strip().lower()
            if self.model_sha256 != normalized:
                raise ValueError(
                    f"Model SHA-256 mismatch: expected {normalized}, got {self.model_sha256}"
                )

        tensors = _validate_and_load_weights(path)
        self._conv_kernels: list[list[list[float]]] = (
            tensors["conv1.weight"].squeeze(1).tolist()
        )
        self._conv_biases: list[float] = tensors["conv1.bias"].tolist()
        self._fc1_w_t: list[list[float]] = tensors["fc1.weight"].T.tolist()
        self._fc1_b: list[float] = tensors["fc1.bias"].tolist()
        self._fc2_w: list[list[float]] = tensors["fc2.weight"].tolist()
        self._fc2_b: list[float] = tensors["fc2.bias"].tolist()

    @staticmethod
    def load_public_context(context_bytes: bytes) -> ts.Context:
        """Deserialize a TenSEAL context and assert it does not contain a secret key."""
        ctx = ts.context_from(context_bytes)
        assert not ctx.is_private(), "Security violation: Edge must not hold secret key!"
        return ctx

    def infer(
        self,
        public_context: ts.Context,
        ciphertext_bytes: bytes,
        windows_nb: int,
    ) -> bytes:
        """Execute Conv2d -> x^2 -> FC1 -> x^2 -> FC2 on encrypted input and return packed logits."""
        assert not public_context.is_private(), "Security violation: Edge must not hold secret key!"
        x = ts.ckks_vector_from(public_context, ciphertext_bytes)

        enc_channels = [
            x.conv2d_im2col(kernel, windows_nb) + bias
            for kernel, bias in zip(self._conv_kernels, self._conv_biases)
        ]
        x = ts.CKKSVector.pack_vectors(enc_channels)
        x.square_()
        x.mm_(self._fc1_w_t)
        x += self._fc1_b
        x.square_()

        logit_blobs = [
            (x.dot(row) + bias).serialize()
            for row, bias in zip(self._fc2_w, self._fc2_b)
        ]
        return pack_ciphertexts(logit_blobs)
