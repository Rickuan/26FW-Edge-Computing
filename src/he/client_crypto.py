"""Client-side CKKS context management, im2col encryption, and logits decryption."""

from __future__ import annotations

import numpy as np
import tenseal as ts
import torch

from src.he.codec import CKKSConfig, DEFAULT_CKKS_CONFIG, unpack_ciphertexts

_INPUT_TOL = 1e-4


def _normalize_image_2d(image: np.ndarray | torch.Tensor) -> np.ndarray:
    """Validate shape (28, 28) or (1, 28, 28) and [-1, 1] range, returning 2D float64 array."""
    arr = image.detach().cpu().numpy() if isinstance(image, torch.Tensor) else np.asarray(image)
    if arr.ndim == 3 and arr.shape == (1, 28, 28):
        arr = arr[0]
    elif arr.shape != (28, 28):
        raise ValueError(f"Expected image shape (28, 28) or (1, 28, 28), got {arr.shape}")

    arr = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Image contains NaN or Inf values")
    if float(arr.min()) < -1.0 - _INPUT_TOL or float(arr.max()) > 1.0 + _INPUT_TOL:
        raise ValueError(
            f"Image values must be normalized to [-1.0, 1.0], got [{arr.min():.4f}, {arr.max():.4f}]"
        )
    return arr


class CKKSContextManager:
    """Manages Client-side CKKS secret key, public context export, encryption, and decryption."""

    def __init__(self, config: CKKSConfig | None = None) -> None:
        self.config = config or DEFAULT_CKKS_CONFIG
        self._ctx = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=self.config.poly_modulus_degree,
            coeff_mod_bit_sizes=self.config.coeff_mod_bit_sizes,
        )
        self._ctx.global_scale = 2**self.config.global_scale_bits
        self._ctx.generate_galois_keys()
        self._ctx.generate_relin_keys()

    def export_public_context_bytes(self) -> bytes:
        """Serialize context without secret key while retaining galois and relin keys."""
        pub_bytes = self._ctx.serialize(
            save_public_key=True,
            save_secret_key=False,
            save_galois_keys=True,
            save_relin_keys=True,
        )
        return pub_bytes

    def encrypt_image(self, image: np.ndarray | torch.Tensor) -> tuple[bytes, int]:
        """Encode and encrypt a single 28x28 image using im2col (kernel=7x7, stride=3)."""
        img_2d = _normalize_image_2d(image)
        enc_vec, windows_nb = ts.im2col_encoding(self._ctx, img_2d.tolist(), 7, 7, 3)
        return enc_vec.serialize(), int(windows_nb)

    def decrypt_logits(self, logits_bytes: bytes, num_classes: int = 26) -> list[float]:
        """Unpack length-prefixed ciphertext bundle and decrypt each class logit."""
        blobs = unpack_ciphertexts(logits_bytes)
        if len(blobs) < num_classes:
            raise ValueError(f"Expected at least {num_classes} logit ciphertexts, got {len(blobs)}")
        return [
            float(ts.ckks_vector_from(self._ctx, blob).decrypt()[0])
            for blob in blobs[:num_classes]
        ]
