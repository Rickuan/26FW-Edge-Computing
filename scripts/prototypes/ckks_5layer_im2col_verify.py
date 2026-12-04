"""B1 prototype: verify TenSEAL im2col + 5-layer x^2 CNN depth, scale, and slot alignment.

Option A architecture (verified on cfg_8192):
1. conv1: 4x conv2d_im2col + bias -> pack_vectors (consumes 2 levels total)
2. act1 : square_
3. fc1  : mm(fc1.T) + bias
4. act2 : square_
5. fc2  : 26x dot(row) + bias -> length-prefixed binary bundle (fits in 8-prime cfg_8192)
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tenseal as ts
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


@dataclass(frozen=True)
class CKKSParams:
    name: str
    poly_modulus_degree: int
    coeff_mod_bit_sizes: list[int]
    global_scale_bits: int


CFG_BLUEPRINT_DEFAULT = CKKSParams(
    name="cfg_8192_default_8primes",
    poly_modulus_degree=8192,
    coeff_mod_bit_sizes=[31, 26, 26, 26, 26, 26, 26, 31],
    global_scale_bits=26,
)


def pack_ciphertexts(blobs: list[bytes]) -> bytes:
    """Pack multiple serialized ciphertexts into one length-prefixed byte buffer."""
    parts = [struct.pack("<I", len(blobs))]
    for blob in blobs:
        parts.append(struct.pack("<I", len(blob)))
        parts.append(blob)
    return b"".join(parts)


def unpack_ciphertexts(payload: bytes) -> list[bytes]:
    """Unpack a length-prefixed byte buffer into individual ciphertext blobs."""
    (count,) = struct.unpack_from("<I", payload, 0)
    offset = 4
    blobs: list[bytes] = []
    for _ in range(count):
        (size,) = struct.unpack_from("<I", payload, offset)
        offset += 4
        blobs.append(payload[offset : offset + size])
        offset += size
    return blobs


def make_random_weights(seed: int = 42) -> dict[str, torch.Tensor]:
    """Generate small random weights matching BLUEPRINTv2.md Section 3.1 contract."""
    gen = torch.Generator().manual_seed(seed)
    return {
        "conv1.weight": torch.randn(4, 1, 7, 7, generator=gen) * 0.05,
        "conv1.bias": torch.randn(4, generator=gen) * 0.05,
        "fc1.weight": torch.randn(64, 256, generator=gen) * 0.05,
        "fc1.bias": torch.randn(64, generator=gen) * 0.05,
        "fc2.weight": torch.randn(26, 64, generator=gen) * 0.05,
        "fc2.bias": torch.randn(26, generator=gen) * 0.05,
    }


def plain_poly_forward(image: torch.Tensor, weights: dict[str, torch.Tensor]) -> np.ndarray:
    """Reference PyTorch forward pass using exact safetensors weights."""
    x = image.unsqueeze(0) if image.ndim == 3 else image
    x = F.conv2d(x, weights["conv1.weight"], weights["conv1.bias"], stride=3, padding=0)
    x = x * x
    x = torch.flatten(x, 1)
    x = F.linear(x, weights["fc1.weight"], weights["fc1.bias"])
    x = x * x
    x = F.linear(x, weights["fc2.weight"], weights["fc2.bias"])
    return x.squeeze(0).detach().cpu().numpy()


def build_context(params: CKKSParams) -> tuple[ts.Context, ts.Context]:
    """Create full (secret) context and stripped public context."""
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=params.poly_modulus_degree,
        coeff_mod_bit_sizes=params.coeff_mod_bit_sizes,
    )
    ctx.global_scale = 2**params.global_scale_bits
    ctx.generate_galois_keys()
    ctx.generate_relin_keys()

    pub_bytes = ctx.serialize(
        save_public_key=True,
        save_secret_key=False,
        save_galois_keys=True,
        save_relin_keys=True,
    )
    pub_ctx = ts.context_from(pub_bytes)
    assert not pub_ctx.is_private(), "Security violation: public context must not hold secret key!"
    return ctx, pub_ctx


def he_forward(
    pub_ctx: ts.Context,
    enc_bytes: bytes,
    windows_nb: int,
    weights: dict[str, torch.Tensor],
) -> bytes:
    """Run 5-layer homomorphic CNN forward pass on Edge (public context only)."""
    x = ts.ckks_vector_from(pub_ctx, enc_bytes)
    conv_kernels = weights["conv1.weight"].squeeze(1).tolist()
    conv_biases = weights["conv1.bias"].tolist()
    fc1_w_t = weights["fc1.weight"].T.tolist()
    fc1_b = weights["fc1.bias"].tolist()
    fc2_w = weights["fc2.weight"].tolist()
    fc2_b = weights["fc2.bias"].tolist()

    enc_channels = [
        x.conv2d_im2col(kernel, windows_nb) + bias
        for kernel, bias in zip(conv_kernels, conv_biases)
    ]
    x = ts.CKKSVector.pack_vectors(enc_channels)
    x.square_()
    x = x.mm(fc1_w_t) + fc1_b
    x.square_()
    logit_blobs = [
        (x.dot(row) + bias).serialize()
        for row, bias in zip(fc2_w, fc2_b)
    ]
    return pack_ciphertexts(logit_blobs)


def run_suite(params: CKKSParams, weights: dict[str, torch.Tensor], images: torch.Tensor, label: str) -> None:
    """Run encryption, HE inference, decryption, and compare with plain_poly."""
    print(f"\n=== [{params.name}] ({label}) ===")
    t0 = time.perf_counter()
    secret_ctx, pub_ctx = build_context(params)
    pub_size_mb = len(pub_ctx.serialize()) / (1024 * 1024)
    print(f"Context build: {(time.perf_counter() - t0)*1000:.1f} ms | Public ctx size: {pub_size_mb:.2f} MB")

    for idx, img in enumerate(images):
        t_enc = time.perf_counter()
        enc_vec, windows_nb = ts.im2col_encoding(secret_ctx, img.squeeze(0).tolist(), 7, 7, 3)
        enc_bytes = enc_vec.serialize()
        enc_ms = (time.perf_counter() - t_enc) * 1000

        t_inf = time.perf_counter()
        out_bytes = he_forward(pub_ctx, enc_bytes, windows_nb, weights)
        inf_ms = (time.perf_counter() - t_inf) * 1000

        t_dec = time.perf_counter()
        he_logits = np.array([
            ts.ckks_vector_from(secret_ctx, blob).decrypt()[0]
            for blob in unpack_ciphertexts(out_bytes)
        ])
        dec_ms = (time.perf_counter() - t_dec) * 1000

        plain_logits = plain_poly_forward(img, weights)
        max_diff = float(np.max(np.abs(he_logits - plain_logits)))
        mean_diff = float(np.mean(np.abs(he_logits - plain_logits)))
        he_pred, plain_pred = int(np.argmax(he_logits)), int(np.argmax(plain_logits))
        print(
            f"  Sample {idx}: windows_nb={windows_nb} | up={len(enc_bytes)/1024:.1f}KB, down={len(out_bytes)/1024:.1f}KB "
            f"| max|Δ|={max_diff:.6f}, mean|Δ|={mean_diff:.6f} "
            f"| pred he={he_pred} vs plain={plain_pred} "
            f"| enc={enc_ms:.1f}ms, inf={inf_ms:.1f}ms, dec={dec_ms:.1f}ms"
        )


def main() -> None:
    gen = torch.Generator().manual_seed(42)
    rand_imgs = torch.rand(2, 1, 28, 28, generator=gen) * 2.0 - 1.0
    rand_weights = make_random_weights(seed=42)

    run_suite(CFG_BLUEPRINT_DEFAULT, rand_weights, rand_imgs, "random small weights")

    weights_path = Path("artifacts/model_poly.safetensors")
    subset_path = Path("data/test_subset_100.pt")
    if weights_path.exists() and subset_path.exists():
        real_weights = load_file(str(weights_path))
        subset = torch.load(subset_path, weights_only=True)
        real_imgs = subset["images"][:3]
        run_suite(CFG_BLUEPRINT_DEFAULT, real_weights, real_imgs, "real model_poly weights")
    else:
        print("\n[Info] Real weights or subset not found; skipped real-weight check.")


if __name__ == "__main__":
    main()
