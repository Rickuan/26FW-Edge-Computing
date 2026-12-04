"""Unit tests for src/cloud/eval_plain.py (BLUEPRINTv2 §3.4 JSON Schema)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.cloud.eval_plain import evaluate_plain_mode
from src.cloud.export import export_model_safetensors
from src.models.cnn import PolyCNN, ReluCNN

REQUIRED_TOP_KEYS = {
    "experiment_id",
    "mode",
    "ckks_params",
    "dataset",
    "metrics",
    "latency_ms",
    "communication_bytes",
    "environment",
}


def _create_dummy_subset(path: Path, n: int = 16) -> None:
    torch.manual_seed(42)
    payload = {
        "images": torch.rand(n, 1, 28, 28) * 2.0 - 1.0,
        "labels": torch.randint(0, 26, (n,), dtype=torch.long),
        "indices": list(range(n)),
        "seed": 42,
    }
    torch.save(payload, path)


def test_evaluate_plain_and_poly_schema(tmp_path: Path) -> None:
    torch.manual_seed(0)
    subset_path = tmp_path / "subset.pt"
    _create_dummy_subset(subset_path, n=16)

    relu_path = tmp_path / "model_relu.safetensors"
    poly_path = tmp_path / "model_poly.safetensors"
    export_model_safetensors(ReluCNN(use_bn=False).eval(), relu_path)
    export_model_safetensors(PolyCNN(use_bn=False).eval(), poly_path)

    out_dir = tmp_path / "results"
    res_poly = evaluate_plain_mode(
        mode="plain_poly",
        split="subset",
        model_path=poly_path,
        poly_ref_path=poly_path,
        subset_path=subset_path,
        output_dir=out_dir,
    )
    res_plain = evaluate_plain_mode(
        mode="plain",
        split="subset",
        model_path=relu_path,
        poly_ref_path=poly_path,
        subset_path=subset_path,
        output_dir=out_dir,
    )

    for fname, res in [
        ("plain_poly_subset100.json", res_poly),
        ("plain_subset100.json", res_plain),
    ]:
        saved = json.loads((out_dir / fname).read_text(encoding="utf-8"))
        assert set(saved.keys()) == REQUIRED_TOP_KEYS
        assert saved == res
        assert saved["ckks_params"] is None
        assert saved["dataset"]["num_samples"] == 16
        assert 0.0 <= saved["metrics"]["top1_accuracy"] <= 1.0
        assert saved["latency_ms"]["end_to_end_mean"] > 0.0
        assert saved["latency_ms"]["end_to_end_p95"] >= saved["latency_ms"]["end_to_end_mean"] * 0.5
        assert saved["communication_bytes"]["uplink_payload_per_sample"] == 0
        assert saved["environment"]["python_version"]

    assert res_poly["metrics"]["argmax_match_rate_vs_plain_poly"] == 1.0
    assert res_poly["metrics"]["max_abs_logit_diff"] == 0.0
    assert res_poly["metrics"]["mean_abs_logit_diff"] == 0.0
