"""Validate blueprint v2 benchmark JSON files."""
import argparse
import json
import math
from pathlib import Path

MODES = ("plain", "plain_poly", "plain_tls", "he", "he_sweep")
STAGES = ("client_encrypt_mean", "network_roundtrip_mean", "edge_infer_mean", "client_decrypt_mean")
BYTES = ("public_context_once", "uplink_payload_per_sample", "downlink_payload_per_sample")


def validate(row):
    def field(path, types, minimum=None, maximum=None):
        value = row
        for key in path.split("."):
            if not isinstance(value, dict) or key not in value:
                raise ValueError(f"{path}: missing field")
            value = value[key]
        if type(value) not in types or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"{path}: invalid type or empty value")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{path}: expected finite number")
        if minimum is not None and value < minimum or maximum is not None and value > maximum:
            raise ValueError(f"{path}: out of range")
        return value

    field("experiment_id", (str,))
    mode = field("mode", (str,))
    if mode not in MODES:
        raise ValueError("mode: unknown mode")
    if mode in ("he", "he_sweep"):
        field("ckks_params.poly_modulus_degree", (int,), 1)
        field("ckks_params.global_scale_bits", (int,), 1)
        bits = field("ckks_params.coeff_mod_bit_sizes", (list,))
        if not bits or any(type(x) is not int or x <= 0 for x in bits):
            raise ValueError("ckks_params.coeff_mod_bit_sizes: expected positive integers")
    else:
        field("ckks_params", (type(None),))
    field("dataset.split", (str,))
    field("dataset.num_samples", (int,), 1)
    field("dataset.seed", (int,))
    for key in ("top1_accuracy", "argmax_match_rate_vs_plain_poly"):
        field("metrics." + key, (int, float), 0, 1)
    for key in ("max_abs_logit_diff", "mean_abs_logit_diff"):
        field("metrics." + key, (int, float), 0)
    for key in (*STAGES, "end_to_end_mean", "end_to_end_p95"):
        field("latency_ms." + key, (int, float), 0)
    for key in BYTES:
        field("communication_bytes." + key, (int,), 0)
    for key in ("python_version", "cpu_model", "git_commit"):
        field("environment." + key, (str,))


def load(path):
    files = [path] if path.is_file() else sorted(path.glob("*.json"))
    rows = []
    for file in files:
        if path.is_dir() and file.name.startswith("train_history_"):
            continue
        try:
            row = json.loads(file.read_text(encoding="utf-8-sig"))
            validate(row)
        except (ValueError, OSError) as exc:
            raise ValueError(f"{file}: {exc}") from exc
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no experiment JSON files")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    try:
        print(f"Validated {len(load(args.input))} experiment(s)")
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
