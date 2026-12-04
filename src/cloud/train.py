"""Training pipeline for ReluCNN (M1) and PolyCNN (M2/M4) on EMNIST Letters.

Includes:
- AdamW + CosineAnnealingLR
- Gradient clipping (max_norm=1.0) for stable x^2 training
- Forward-hook activation range monitoring (max abs & p99) for CKKS safety
- Automatic BN folding + safetensors export + SHA-256 digest generation
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.cloud.dataset import (
    DEFAULT_DATA_DIR,
    DEFAULT_SEED,
    DEFAULT_SUBSET_PATH,
    fix_emnist_orientation,
    get_emnist_datasets,
    load_test_subset,
    normalize_to_neg_one_one,
)
from src.cloud.export import export_model_safetensors, load_model_from_safetensors, verify_model_sha256
from src.models.cnn import PolyCNN, ReluCNN, _BaseLetterCNN


def _to_fast_tensor_dataset(emnist_ds: Any) -> TensorDataset:
    """Preload EMNIST uint8 tensors into memory with identical preprocessing."""
    images = emnist_ds.data.to(dtype=torch.float32).div_(255.0).unsqueeze(1)
    images = normalize_to_neg_one_one(fix_emnist_orientation(images))
    labels = emnist_ds.targets.to(dtype=torch.long) - 1
    ref_img, ref_lbl = emnist_ds[0]
    assert torch.allclose(images[0], ref_img, atol=1e-6), "Fast preload image mismatch"
    assert int(labels[0].item()) == int(ref_lbl), "Fast preload label mismatch"
    return TensorDataset(images, labels)


class ActivationMonitor:
    """Track max(|x|) and 99th-percentile(|x|) at act1 and act2 outputs."""

    def __init__(self, model: _BaseLetterCNN) -> None:
        self._records: dict[str, list[torch.Tensor]] = {"act1": [], "act2": []}
        self._handles = [
            model.act1.register_forward_hook(self._make_hook("act1")),
            model.act2.register_forward_hook(self._make_hook("act2")),
        ]

    def _make_hook(self, name: str):
        def _hook(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            self._records[name].append(out.detach().abs().reshape(-1).cpu())
        return _hook

    def summary(self) -> dict[str, dict[str, float]]:
        stats: dict[str, dict[str, float]] = {}
        for name, chunks in self._records.items():
            if not chunks:
                continue
            vals = torch.cat(chunks)
            stats[name] = {
                "max_abs": float(vals.max().item()),
                "p99_abs": float(torch.quantile(vals, 0.99).item()),
            }
        return stats

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(
    model: _BaseLetterCNN,
    loader: DataLoader,
    device: torch.device,
    monitor_acts: bool = False,
) -> tuple[float, float, dict[str, dict[str, float]]]:
    """Evaluate cross-entropy loss, top-1 accuracy, and optional activation ranges."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    monitor = ActivationMonitor(model) if monitor_acts else None

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += labels.size(0)

    act_stats = monitor.summary() if monitor is not None else {}
    if monitor is not None:
        monitor.close()
    return total_loss / total, correct / total, act_stats


def train_model(
    model_type: str = "poly",
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    use_bn: bool = True,
    seed: int = DEFAULT_SEED,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_path: str | Path | None = None,
    sha256_path: str | Path | None = None,
    history_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train ReluCNN or PolyCNN, fold BN, and export safetensors + optional SHA-256."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cls: type[_BaseLetterCNN] = PolyCNN if model_type == "poly" else ReluCNN
    model = model_cls(use_bn=use_bn).to(device)

    raw_train_ds, raw_test_ds = get_emnist_datasets(data_dir=data_dir, download=True)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        _to_fast_tensor_dataset(raw_train_ds),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
    )
    test_loader = DataLoader(
        _to_fast_tensor_dataset(raw_test_ds),
        batch_size=batch_size,
        shuffle=False,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_act_stats: dict[str, dict[str, float]] = {}
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    print(f"Training {model_cls.__name__} (use_bn={use_bn}) on {device} for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)
        scheduler.step()

        val_loss, val_acc, act_stats = evaluate(model, test_loader, device, monitor_acts=True)
        a1 = act_stats.get("act1", {})
        a2 = act_stats.get("act2", {})
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | train_loss={running_loss/seen:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc*100:.2f}% | "
            f"act1(max={a1.get('max_abs', 0):.2f}, p99={a1.get('p99_abs', 0):.2f}) | "
            f"act2(max={a2.get('max_abs', 0):.2f}, p99={a2.get('p99_abs', 0):.2f})"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(running_loss / seen, 6),
                "val_loss": round(val_loss, 6),
                "val_acc": round(val_acc, 6),
                "act1": a1,
                "act2": a2,
            }
        )
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            best_act_stats = act_stats

    if history_path is not None:
        hist_file = Path(history_path)
        hist_file.parent.mkdir(parents=True, exist_ok=True)
        hist_file.write_text(json.dumps(history, indent=2), encoding="utf-8")

    model.load_state_dict(best_state)
    out = Path(output_path) if output_path else Path(f"artifacts/model_{model_type}.safetensors")
    sha = Path(sha256_path) if sha256_path else (
        Path("artifacts/model_poly.sha256") if model_type == "poly" else None
    )
    digest = export_model_safetensors(model, out, sha256_path=sha)
    if sha is not None:
        assert verify_model_sha256(out, sha), "Exported SHA-256 verification failed!"

    # Verify folded reload matches training eval model and check 100-sample subset accuracy
    reloaded = load_model_from_safetensors(model_cls, out, device=device)
    subset_acc = None
    if DEFAULT_SUBSET_PATH.exists():
        sub = load_test_subset(DEFAULT_SUBSET_PATH)
        with torch.no_grad():
            imgs = sub["images"].to(device)
            lbls = sub["labels"].to(device)
            raw_logits = model.eval()(imgs)
            rel_logits = reloaded(imgs)
            fold_err = (raw_logits - rel_logits).abs().max().item()
            assert fold_err < 1e-4, f"Folded reload mismatch: {fold_err}"
            subset_acc = float((rel_logits.argmax(dim=1) == lbls).float().mean().item())

    elapsed = time.perf_counter() - t0
    print(
        f"Done in {elapsed:.1f}s | best_val_acc={best_acc*100:.2f}% | "
        f"subset100_acc={subset_acc*100:.2f}% | saved={out} | sha256={digest[:16]}..."
        if subset_acc is not None
        else f"Done in {elapsed:.1f}s | best_val_acc={best_acc*100:.2f}% | saved={out} | sha256={digest[:16]}..."
    )
    return {
        "model_type": model_type,
        "best_val_acc": best_acc,
        "subset100_acc": subset_acc,
        "act_stats": best_act_stats,
        "output_path": str(out),
        "sha256": digest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EMNIST Variant A CNN (ReLU or Poly).")
    parser.add_argument("--model", choices=["relu", "poly"], required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--no-bn", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--sha256", type=Path, default=None)
    parser.add_argument("--history-out", type=Path, default=None)
    args = parser.parse_args()

    train_model(
        model_type=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        use_bn=not args.no_bn,
        seed=args.seed,
        output_path=args.output,
        sha256_path=args.sha256,
        history_path=args.history_out,
    )


if __name__ == "__main__":
    main()
