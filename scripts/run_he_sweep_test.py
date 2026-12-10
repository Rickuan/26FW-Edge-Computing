"""Unit & dry-run tests for scripts/run_he_sweep.py."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from scripts.run_he_sweep import SWEEP_CONFIGS, run_sweep


def _write_synthetic_artifacts(tmp_path: Path, num_samples: int = 4) -> tuple[Path, Path]:
    gen = torch.Generator().manual_seed(42)
    weights = {
        "conv1.weight": (torch.randn(4, 1, 7, 7, generator=gen) * 0.05).to(torch.float32),
        "conv1.bias": (torch.randn(4, generator=gen) * 0.05).to(torch.float32),
        "fc1.weight": (torch.randn(64, 256, generator=gen) * 0.05).to(torch.float32),
        "fc1.bias": (torch.randn(64, generator=gen) * 0.05).to(torch.float32),
        "fc2.weight": (torch.randn(26, 64, generator=gen) * 0.05).to(torch.float32),
        "fc2.bias": (torch.randn(26, generator=gen) * 0.05).to(torch.float32),
    }
    weights_path = tmp_path / "model_poly.safetensors"
    save_file(weights, str(weights_path))

    subset = {
        "images": torch.rand(num_samples, 1, 28, 28, generator=gen) * 2.0 - 1.0,
        "labels": torch.randint(0, 26, (num_samples,), generator=gen),
        "indices": list(range(num_samples)),
        "seed": 42,
    }
    subset_path = tmp_path / "test_subset.pt"
    torch.save(subset, subset_path)
    return weights_path, subset_path


def _assert_valid_schema(data: dict, expected_n: int) -> None:
    required_top = {
        "experiment_id",
        "mode",
        "ckks_params",
        "dataset",
        "metrics",
        "latency_ms",
        "communication_bytes",
        "environment",
    }
    assert required_top.issubset(data.keys())
    assert data["mode"] == "he_sweep"
    assert data["dataset"]["num_samples"] == expected_n
    assert data["dataset"]["seed"] == 42
    assert data["latency_ms"]["network_roundtrip_mean"] == 0.0

    for section in ("metrics", "latency_ms", "communication_bytes"):
        for val in data[section].values():
            assert isinstance(val, (int, float))
            assert math.isfinite(val)


def test_sweep_configs_contain_four_controlled_variants() -> None:
    assert set(SWEEP_CONFIGS.keys()) == {
        "cfg8192_s24",
        "cfg8192_s26",
        "cfg16384_s26",
        "cfg16384_s30",
    }


def test_dry_run_sweep_json_schema(tmp_path: Path) -> None:
    weights_path, subset_path = _write_synthetic_artifacts(tmp_path, num_samples=2)
    out_dir = tmp_path / "raw"

    written = run_sweep(
        weights_path=weights_path,
        subset_path=subset_path,
        output_dir=out_dir,
        num_samples=2,
        tags=["cfg8192_s24", "cfg8192_s26"],
        warmup=False,
    )
    assert len(written) == 2
    for path in written:
        data = json.loads(path.read_text(encoding="utf-8"))
        _assert_valid_schema(data, expected_n=2)


def test_invalid_tag_raises(tmp_path: Path) -> None:
    weights_path, subset_path = _write_synthetic_artifacts(tmp_path, num_samples=2)
    with pytest.raises(ValueError, match="Unknown sweep config tag"):
        run_sweep(
            weights_path=weights_path,
            subset_path=subset_path,
            output_dir=tmp_path / "raw",
            num_samples=2,
            tags=["nonexistent_cfg"],
        )
