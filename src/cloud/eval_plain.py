"""Plaintext baseline evaluator for M1 (plain) and M2 (plain_poly).

Conforms to BLUEPRINTv2.md Section 3.4 JSON Schema and Section 4.1 experiments.
Evaluates exported safetensors models on CPU and writes results to results/raw/.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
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
from src.cloud.export import load_model_from_safetensors
from src.models.cnn import PolyCNN, ReluCNN, _BaseLetterCNN

DEFAULT_RESULTS_DIR = Path("results/raw")
DEFAULT_RELU_WEIGHTS = Path("artifacts/model_relu.safetensors")
DEFAULT_POLY_WEIGHTS = Path("artifacts/model_poly.safetensors")


def get_git_commit() -> str:
    """Return short git commit hash or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def get_environment_info() -> dict[str, str]:
    """Collect runtime environment metadata per BLUEPRINTv2 Section 3.4."""
    return {
        "python_version": platform.python_version(),
        "cpu_model": platform.processor() or platform.machine() or "unknown",
        "git_commit": get_git_commit(),
    }


def _load_split_tensors(
    split: str,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    subset_path: str | Path = DEFAULT_SUBSET_PATH,
) -> tuple[torch.Tensor, torch.Tensor, str, int]:
    """Return (images, labels, split_name, seed) for 'subset' or 'full'."""
    if split == "subset":
        payload = load_test_subset(subset_path)
        return payload["images"], payload["labels"], "test_subset", int(payload["seed"])
    if split == "full":
        _, raw_test = get_emnist_datasets(data_dir=data_dir, download=True)
        images = raw_test.data.to(dtype=torch.float32).div_(255.0).unsqueeze(1)
        images = normalize_to_neg_one_one(fix_emnist_orientation(images))
        labels = raw_test.targets.to(dtype=torch.long) - 1
        return images, labels, "test_full", DEFAULT_SEED
    raise ValueError(f"Unsupported split: {split}")


@torch.no_grad()
def _collect_logits(model: _BaseLetterCNN, images: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    """Run batched CPU inference to collect all logits cleanly."""
    loader = DataLoader(TensorDataset(images), batch_size=batch_size, shuffle=False)
    chunks = [model(batch[0]) for batch in loader]
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def _measure_single_sample_latency_ms(
    model: _BaseLetterCNN,
    images: torch.Tensor,
    max_timing_samples: int = 200,
    warmup: int = 5,
) -> tuple[float, float]:
    """Measure per-sample (batch=1) CPU latency mean and p95 in milliseconds."""
    n = min(len(images), max_timing_samples)
    for i in range(min(warmup, n)):
        _ = model(images[i : i + 1])

    latencies_ms: list[float] = []
    for i in range(n):
        sample = images[i : i + 1]
        t0 = time.perf_counter()
        _ = model(sample)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return float(arr.mean()), float(np.percentile(arr, 95))


def evaluate_plain_mode(
    mode: str,
    split: str,
    model_path: str | Path,
    poly_ref_path: str | Path | None = None,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    subset_path: str | Path = DEFAULT_SUBSET_PATH,
    output_dir: str | Path = DEFAULT_RESULTS_DIR,
    tag: str | None = None,
) -> dict[str, Any]:
    """Evaluate 'plain' (M1) or 'plain_poly' (M2) and write BLUEPRINTv2 §3.4 JSON."""
    if mode not in {"plain", "plain_poly"}:
        raise ValueError(f"Unsupported mode: {mode}")

    model_cls: type[_BaseLetterCNN] = ReluCNN if mode == "plain" else PolyCNN
    model = load_model_from_safetensors(model_cls, model_path, device="cpu")
    images, labels, split_name, seed = _load_split_tensors(
        split=split,
        data_dir=data_dir,
        subset_path=subset_path,
    )

    logits = _collect_logits(model, images)
    preds = logits.argmax(dim=1)
    top1_acc = float((preds == labels).float().mean().item())

    if mode == "plain_poly":
        argmax_match = 1.0
        max_diff = 0.0
        mean_diff = 0.0
    elif poly_ref_path is not None and Path(poly_ref_path).exists():
        ref_model = load_model_from_safetensors(PolyCNN, poly_ref_path, device="cpu")
        ref_logits = _collect_logits(ref_model, images)
        diff = (logits - ref_logits).abs()
        argmax_match = float((preds == ref_logits.argmax(dim=1)).float().mean().item())
        max_diff = float(diff.max().item())
        mean_diff = float(diff.mean().item())
    else:
        argmax_match = 0.0
        max_diff = 0.0
        mean_diff = 0.0

    mean_ms, p95_ms = _measure_single_sample_latency_ms(model, images)
    num_samples = int(len(labels))
    resolved_tag = tag or ("subset100" if split == "subset" else "full")

    result: dict[str, Any] = {
        "experiment_id": f"{mode}_{resolved_tag}_n{num_samples}",
        "mode": mode,
        "ckks_params": None,
        "dataset": {
            "split": split_name,
            "num_samples": num_samples,
            "seed": seed,
        },
        "metrics": {
            "top1_accuracy": round(top1_acc, 6),
            "argmax_match_rate_vs_plain_poly": round(argmax_match, 6),
            "max_abs_logit_diff": round(max_diff, 6),
            "mean_abs_logit_diff": round(mean_diff, 6),
        },
        "latency_ms": {
            "end_to_end_mean": round(mean_ms, 4),
            "end_to_end_p95": round(p95_ms, 4),
            "client_encrypt_mean": 0.0,
            "network_roundtrip_mean": 0.0,
            "edge_infer_mean": round(mean_ms, 4),
            "client_decrypt_mean": 0.0,
        },
        "communication_bytes": {
            "public_context_once": 0,
            "uplink_payload_per_sample": 0,
            "downlink_payload_per_sample": 0,
        },
        "environment": get_environment_info(),
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{mode}_{resolved_tag}.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[{result['experiment_id']}] acc={top1_acc*100:.2f}% | "
        f"latency={mean_ms:.3f}ms (p95={p95_ms:.3f}ms) -> {out_file}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate M1 (plain) and M2 (plain_poly) baselines.")
    parser.add_argument("--mode", choices=["plain", "plain_poly", "all"], default="all")
    parser.add_argument("--split", choices=["subset", "full", "all"], default="all")
    parser.add_argument("--relu-weights", type=Path, default=DEFAULT_RELU_WEIGHTS)
    parser.add_argument("--poly-weights", type=Path, default=DEFAULT_POLY_WEIGHTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()

    modes = ["plain", "plain_poly"] if args.mode == "all" else [args.mode]
    splits = ["subset", "full"] if args.split == "all" else [args.split]
    for mode in modes:
        weights = args.relu_weights if mode == "plain" else args.poly_weights
        for split in splits:
            evaluate_plain_mode(
                mode=mode,
                split=split,
                model_path=weights,
                poly_ref_path=args.poly_weights,
                output_dir=args.output_dir,
            )


if __name__ == "__main__":
    main()
