"""M5 CKKS parameter sweep runner (RQ3: 8192 vs 16384 & scale sensitivity).

Runs local Client->Edge->Client CKKS inference across 4 controlled configurations:
  - cfg8192_s24  : N=8192,  [30, 24*6, 30], scale=2^24
  - cfg8192_s26  : N=8192,  [31, 26*6, 31], scale=2^26 (baseline)
  - cfg16384_s26 : N=16384, [40, 26*6, 40], scale=2^26 (isolates N=8192 vs 16384)
  - cfg16384_s30 : N=16384, [40, 30*6, 40], scale=2^30 (high-precision large N)

Outputs BLUEPRINTv2.md Section 3.4 JSON files to results/raw/he_sweep_{tag}_n{N}.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from src.he.client_crypto import CKKSContextManager
from src.he.codec import CKKSConfig
from src.he.edge_inferencer import EncryptedCNNInferencer

SWEEP_CONFIGS: dict[str, CKKSConfig] = {
    "cfg8192_s24": CKKSConfig(
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[30, 24, 24, 24, 24, 24, 24, 30],
        global_scale_bits=24,
    ),
    "cfg8192_s26": CKKSConfig(
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[31, 26, 26, 26, 26, 26, 26, 31],
        global_scale_bits=26,
    ),
    "cfg16384_s26": CKKSConfig(
        poly_modulus_degree=16384,
        coeff_mod_bit_sizes=[40, 26, 26, 26, 26, 26, 26, 40],
        global_scale_bits=26,
    ),
    "cfg16384_s30": CKKSConfig(
        poly_modulus_degree=16384,
        coeff_mod_bit_sizes=[40, 30, 30, 30, 30, 30, 30, 40],
        global_scale_bits=30,
    ),
}


def _get_cpu_model() -> str:
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine() or "unknown"


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _plain_poly_logits(images: torch.Tensor, weights_path: Path) -> np.ndarray:
    weights = load_file(str(weights_path))
    with torch.no_grad():
        x = F.conv2d(images, weights["conv1.weight"], weights["conv1.bias"], stride=3, padding=0)
        x = x * x
        x = torch.flatten(x, 1)
        x = F.linear(x, weights["fc1.weight"], weights["fc1.bias"])
        x = x * x
        x = F.linear(x, weights["fc2.weight"], weights["fc2.bias"])
    return x.cpu().numpy().astype(np.float64)


def run_single_config(
    tag: str,
    config: CKKSConfig,
    images: torch.Tensor,
    labels: np.ndarray,
    plain_logits: np.ndarray,
    inferencer: EncryptedCNNInferencer,
    warmup: bool = True,
) -> dict:
    """Benchmark one CKKSConfig across the given images and return §3.4 JSON dict."""
    num_samples = int(images.shape[0])
    mgr = CKKSContextManager(config)
    pub_bytes = mgr.export_public_context_bytes()
    pub_ctx = EncryptedCNNInferencer.load_public_context(pub_bytes)
    pub_ctx_bytes = len(pub_bytes)

    if warmup and num_samples > 0:
        w_ct, w_nb = mgr.encrypt_image(images[0])
        w_out = inferencer.infer(pub_ctx, w_ct, w_nb)
        _ = mgr.decrypt_logits(w_out)

    enc_ms_list: list[float] = []
    inf_ms_list: list[float] = []
    dec_ms_list: list[float] = []
    e2e_ms_list: list[float] = []
    up_bytes_list: list[int] = []
    down_bytes_list: list[int] = []
    he_logits_list: list[list[float]] = []

    for img in images:
        t0 = time.perf_counter()
        ct_bytes, windows_nb = mgr.encrypt_image(img)
        t1 = time.perf_counter()
        out_bytes = inferencer.infer(pub_ctx, ct_bytes, windows_nb)
        t2 = time.perf_counter()
        logits = mgr.decrypt_logits(out_bytes, num_classes=26)
        t3 = time.perf_counter()

        enc_ms = (t1 - t0) * 1000.0
        inf_ms = (t2 - t1) * 1000.0
        dec_ms = (t3 - t2) * 1000.0
        enc_ms_list.append(enc_ms)
        inf_ms_list.append(inf_ms)
        dec_ms_list.append(dec_ms)
        e2e_ms_list.append(enc_ms + inf_ms + dec_ms)
        up_bytes_list.append(len(ct_bytes))
        down_bytes_list.append(len(out_bytes))
        he_logits_list.append(logits)

    he_logits = np.asarray(he_logits_list, dtype=np.float64)
    abs_diff = np.abs(he_logits - plain_logits)
    he_preds = np.argmax(he_logits, axis=1)
    plain_preds = np.argmax(plain_logits, axis=1)

    result = {
        "experiment_id": f"he_sweep_{tag}_n{num_samples}",
        "mode": "he_sweep",
        "ckks_params": {
            "poly_modulus_degree": int(config.poly_modulus_degree),
            "coeff_mod_bit_sizes": [int(b) for b in config.coeff_mod_bit_sizes],
            "global_scale_bits": int(config.global_scale_bits),
        },
        "dataset": {
            "split": "test_subset",
            "num_samples": num_samples,
            "seed": 42,
        },
        "metrics": {
            "top1_accuracy": round(float(np.mean(he_preds == labels)), 6),
            "argmax_match_rate_vs_plain_poly": round(float(np.mean(he_preds == plain_preds)), 6),
            "max_abs_logit_diff": round(float(np.max(abs_diff)), 6),
            "mean_abs_logit_diff": round(float(np.mean(abs_diff)), 6),
        },
        "latency_ms": {
            "end_to_end_mean": round(float(np.mean(e2e_ms_list)), 4),
            "end_to_end_p95": round(float(np.percentile(e2e_ms_list, 95)), 4),
            "client_encrypt_mean": round(float(np.mean(enc_ms_list)), 4),
            "network_roundtrip_mean": 0.0,
            "edge_infer_mean": round(float(np.mean(inf_ms_list)), 4),
            "client_decrypt_mean": round(float(np.mean(dec_ms_list)), 4),
        },
        "communication_bytes": {
            "public_context_once": int(pub_ctx_bytes),
            "uplink_payload_per_sample": int(round(float(np.mean(up_bytes_list)))),
            "downlink_payload_per_sample": int(round(float(np.mean(down_bytes_list)))),
        },
        "environment": {
            "python_version": platform.python_version(),
            "cpu_model": _get_cpu_model(),
            "git_commit": _get_git_commit(),
        },
    }

    del pub_ctx, pub_bytes, mgr
    gc.collect()
    return result


def run_sweep(
    weights_path: Path,
    subset_path: Path,
    output_dir: Path,
    num_samples: int = 100,
    tags: list[str] | None = None,
    warmup: bool = True,
) -> list[Path]:
    """Run sweep for selected config tags and write JSON results to output_dir."""
    selected_tags = tags or list(SWEEP_CONFIGS.keys())
    for tag in selected_tags:
        if tag not in SWEEP_CONFIGS:
            raise ValueError(f"Unknown sweep config tag '{tag}'. Valid: {list(SWEEP_CONFIGS)}")

    subset = torch.load(subset_path, weights_only=True)
    images: torch.Tensor = subset["images"][:num_samples]
    labels: np.ndarray = subset["labels"][:num_samples].cpu().numpy()
    plain_logits = _plain_poly_logits(images, weights_path)
    inferencer = EncryptedCNNInferencer(weights_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for tag in selected_tags:
        print(f"[M5 Sweep] Running {tag} on n={len(images)} samples...")
        record = run_single_config(
            tag=tag,
            config=SWEEP_CONFIGS[tag],
            images=images,
            labels=labels,
            plain_logits=plain_logits,
            inferencer=inferencer,
            warmup=warmup,
        )
        out_path = output_dir / f"he_sweep_{tag}_n{len(images)}.json"
        out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        written.append(out_path)
        print(
            f"  -> {out_path} | acc={record['metrics']['top1_accuracy']:.4f}, "
            f"max|Δ|={record['metrics']['max_abs_logit_diff']:.4f}, "
            f"e2e={record['latency_ms']['end_to_end_mean']:.1f}ms, "
            f"ctx={record['communication_bytes']['public_context_once']/1048576:.1f}MB"
        )
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M5 CKKS parameter sweep.")
    parser.add_argument("--weights", type=Path, default=Path("artifacts/model_poly.safetensors"))
    parser.add_argument("--subset", type=Path, default=Path("data/test_subset_100.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--tags", nargs="+", default=None, help="Subset of config tags to run.")
    parser.add_argument("--no-warmup", action="store_true", help="Disable 1-sample warmup.")
    args = parser.parse_args()

    run_sweep(
        weights_path=args.weights,
        subset_path=args.subset,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        tags=args.tags,
        warmup=not args.no_warmup,
    )


if __name__ == "__main__":
    main()
