"""B4 numerical accuracy & security test suite for CKKS encrypted CNN inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from src.he.client_crypto import CKKSContextManager
from src.he.edge_inferencer import EncryptedCNNInferencer

_OFFICIAL_WEIGHTS = Path("artifacts/model_poly.safetensors")
_OFFICIAL_SUBSET = Path("data/test_subset_100.pt")


def plain_poly_forward(images: torch.Tensor, weights: dict[str, torch.Tensor]) -> np.ndarray:
    """Reference PyTorch forward pass using exact safetensors weights (no BN)."""
    x = images.unsqueeze(0) if images.ndim == 3 else images
    with torch.no_grad():
        x = F.conv2d(x, weights["conv1.weight"], weights["conv1.bias"], stride=3, padding=0)
        x = x * x
        x = torch.flatten(x, 1)
        x = F.linear(x, weights["fc1.weight"], weights["fc1.bias"])
        x = x * x
        x = F.linear(x, weights["fc2.weight"], weights["fc2.bias"])
    return x.cpu().numpy()


def _make_random_weights(seed: int = 42, scale: float = 0.05) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {
        "conv1.weight": (torch.randn(4, 1, 7, 7, generator=gen) * scale).to(torch.float32),
        "conv1.bias": (torch.randn(4, generator=gen) * scale).to(torch.float32),
        "fc1.weight": (torch.randn(64, 256, generator=gen) * scale).to(torch.float32),
        "fc1.bias": (torch.randn(64, generator=gen) * scale).to(torch.float32),
        "fc2.weight": (torch.randn(26, 64, generator=gen) * scale).to(torch.float32),
        "fc2.bias": (torch.randn(26, generator=gen) * scale).to(torch.float32),
    }


def _run_he_batch(
    weights_path: Path,
    images: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Run CKKS client encryption -> Edge HE inference -> client decryption."""
    mgr = CKKSContextManager()
    pub_ctx = EncryptedCNNInferencer.load_public_context(mgr.export_public_context_bytes())
    inferencer = EncryptedCNNInferencer(weights_path)

    he_logits_list: list[list[float]] = []
    for img in images:
        ct_bytes, windows_nb = mgr.encrypt_image(img)
        out_bytes = inferencer.infer(pub_ctx, ct_bytes, windows_nb)
        he_logits_list.append(mgr.decrypt_logits(out_bytes, num_classes=26))

    plain_logits = plain_poly_forward(images, load_file(str(weights_path)))
    return np.asarray(he_logits_list, dtype=np.float64), plain_logits.astype(np.float64)


def test_security_rejects_private_context(tmp_path: Path) -> None:
    """Edge inferencer must reject any TenSEAL context containing a secret key."""
    weights_path = tmp_path / "rand.safetensors"
    save_file(_make_random_weights(), str(weights_path))
    inferencer = EncryptedCNNInferencer(weights_path)

    mgr = CKKSContextManager()
    private_bytes = mgr._ctx.serialize(save_secret_key=True)
    with pytest.raises(AssertionError, match="secret key"):
        EncryptedCNNInferencer.load_public_context(private_bytes)

    ct_bytes, windows_nb = mgr.encrypt_image(torch.zeros(1, 28, 28))
    with pytest.raises(AssertionError, match="secret key"):
        inferencer.infer(mgr._ctx, ct_bytes, windows_nb)


def test_random_weights_end_to_end(tmp_path: Path) -> None:
    """Day 2 baseline: 5 random images with small weights must have max|Δ| < 0.1."""
    weights_path = tmp_path / "rand.safetensors"
    save_file(_make_random_weights(seed=42), str(weights_path))

    gen = torch.Generator().manual_seed(42)
    images = torch.rand(5, 1, 28, 28, generator=gen) * 2.0 - 1.0

    he_logits, plain_logits = _run_he_batch(weights_path, images)
    max_diff = float(np.max(np.abs(he_logits - plain_logits)))
    match_rate = float(np.mean(np.argmax(he_logits, axis=1) == np.argmax(plain_logits, axis=1)))

    assert max_diff < 0.1
    assert match_rate == 1.0


@pytest.mark.slow
@pytest.mark.skipif(
    not (_OFFICIAL_WEIGHTS.exists() and _OFFICIAL_SUBSET.exists()),
    reason="Official model_poly.safetensors or test_subset_100.pt not present",
)
def test_official_weights_100_samples() -> None:
    """Day 3 integration: verify all 100 samples of test_subset_100.pt against plain_poly."""
    subset = torch.load(_OFFICIAL_SUBSET, weights_only=True)
    images: torch.Tensor = subset["images"]
    labels: np.ndarray = subset["labels"].cpu().numpy()

    he_logits, plain_logits = _run_he_batch(_OFFICIAL_WEIGHTS, images)
    abs_diff = np.abs(he_logits - plain_logits)
    max_diff = float(np.max(abs_diff))
    mean_diff = float(np.mean(abs_diff))

    he_preds = np.argmax(he_logits, axis=1)
    plain_preds = np.argmax(plain_logits, axis=1)
    top1_acc = float(np.mean(he_preds == labels))
    match_rate = float(np.mean(he_preds == plain_preds))

    print(
        f"\n[B4 100-sample summary] top1_acc={top1_acc:.4f}, "
        f"argmax_match={match_rate:.4f}, max|Δ|={max_diff:.6f}, mean|Δ|={mean_diff:.6f}"
    )

    assert match_rate >= 0.95
    assert top1_acc >= 0.85
