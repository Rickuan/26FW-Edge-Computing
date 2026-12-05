"""Client inference runner for M3 (plain_tls) and M4 (he) over HTTPS.

Measures 4-stage latency (encrypt, network round-trip, Edge compute, decrypt),
communication payload bytes, and accuracy/error metrics vs. local plain_poly,
exporting JSON conforming to BLUEPRINTv2.md Section 3.4.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import torch

from src.cloud.dataset import DEFAULT_SUBSET_PATH, load_test_subset
from src.cloud.eval_plain import DEFAULT_RESULTS_DIR, get_environment_info
from src.cloud.export import load_model_from_safetensors
from src.he.client_crypto import CKKSContextManager
from src.he.codec import CKKSConfig, DEFAULT_CKKS_CONFIG, decode_b64, encode_b64
from src.models.cnn import PolyCNN

DEFAULT_SERVER_URL = "https://localhost:8443"
DEFAULT_CA_CERT = Path("certs/edge.crt")
DEFAULT_POLY_WEIGHTS = Path("artifacts/model_poly.safetensors")
DEFAULT_TIMEOUT_S = 60.0
_JSON_HEADERS = {"Content-Type": "application/json"}


def _file_sha256(path: Path) -> str:
    """Compute lowercase hex SHA-256 digest of a local file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compute_plain_poly_reference(
    poly_weights: Path,
    images: torch.Tensor,
) -> np.ndarray:
    """Run local CPU PolyCNN forward pass to obtain plain_poly reference logits."""
    model = load_model_from_safetensors(PolyCNN, poly_weights, device="cpu")
    with torch.no_grad():
        return model(images).cpu().numpy().astype(np.float64)


def _preflight_health(
    client: httpx.Client,
    base_url: str,
    poly_weights: Path,
) -> None:
    """Verify Edge Server /health status and confirm model SHA-256 matches local weights."""
    try:
        resp = client.get(f"{base_url}/health")
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Failed to connect to Edge Server at {base_url}/health: {exc}") from exc

    if resp.status_code != 200:
        raise RuntimeError(f"Edge /health returned HTTP {resp.status_code}: {resp.text}")

    data = resp.json()
    if data.get("status") != "ok":
        raise RuntimeError(f"Edge /health unhealthy payload: {data}")

    local_sha = _file_sha256(poly_weights)
    remote_sha = str(data.get("model_sha256", "")).strip().lower()
    if remote_sha != local_sha:
        raise RuntimeError(
            f"Model SHA-256 mismatch between Edge ({remote_sha}) and local {poly_weights} ({local_sha})"
        )


def _register_he_session(
    client: httpx.Client,
    base_url: str,
    crypto: CKKSContextManager,
) -> tuple[str, int]:
    """Upload public CKKS context to POST /session and return (session_id, json_bytes)."""
    pub_bytes = crypto.export_public_context_bytes()
    body = json.dumps({"public_context": encode_b64(pub_bytes)}).encode("utf-8")
    try:
        resp = client.post(f"{base_url}/session", content=body, headers=_JSON_HEADERS)
    except httpx.HTTPError as exc:
        raise RuntimeError(f"POST /session failed: {exc}") from exc

    if resp.status_code != 200:
        raise RuntimeError(f"POST /session returned HTTP {resp.status_code}: {resp.text}")

    session_id = str(resp.json()["session_id"])
    return session_id, len(body)


def _infer_single_plain_tls(
    client: httpx.Client,
    base_url: str,
    image_2d: np.ndarray,
) -> tuple[np.ndarray, dict[str, float], int, int]:
    """Run one sample via POST /infer/plain and return (logits, timings_ms, up, down)."""
    req_bytes = json.dumps({"image_list": image_2d.tolist()}).encode("utf-8")
    t0 = time.perf_counter()
    resp = client.post(f"{base_url}/infer/plain", content=req_bytes, headers=_JSON_HEADERS)
    http_rtt_ms = (time.perf_counter() - t0) * 1000.0
    if resp.status_code != 200:
        raise RuntimeError(f"POST /infer/plain failed with HTTP {resp.status_code}: {resp.text}")

    payload = resp.json()
    edge_ms = float(payload["edge_compute_ms"])
    net_ms = max(0.0, http_rtt_ms - edge_ms)
    logits = np.asarray(payload["logits"], dtype=np.float64)
    timings = {
        "encrypt": 0.0,
        "network": net_ms,
        "edge": edge_ms,
        "decrypt": 0.0,
        "e2e": http_rtt_ms,
    }
    return logits, timings, len(req_bytes), len(resp.content)


def _infer_single_he(
    client: httpx.Client,
    base_url: str,
    session_id: str,
    crypto: CKKSContextManager,
    image_2d: np.ndarray,
) -> tuple[np.ndarray, dict[str, float], int, int]:
    """Run one sample via POST /infer/he and return (logits, timings_ms, up, down)."""
    t_enc = time.perf_counter()
    ct_bytes, windows_nb = crypto.encrypt_image(image_2d)
    encrypt_ms = (time.perf_counter() - t_enc) * 1000.0

    req_bytes = json.dumps(
        {
            "session_id": session_id,
            "ciphertext_b64": encode_b64(ct_bytes),
            "windows_nb": windows_nb,
        }
    ).encode("utf-8")

    t_http = time.perf_counter()
    resp = client.post(f"{base_url}/infer/he", content=req_bytes, headers=_JSON_HEADERS)
    http_rtt_ms = (time.perf_counter() - t_http) * 1000.0
    if resp.status_code != 200:
        raise RuntimeError(f"POST /infer/he failed with HTTP {resp.status_code}: {resp.text}")

    payload = resp.json()
    edge_ms = float(payload["edge_compute_ms"])
    net_ms = max(0.0, http_rtt_ms - edge_ms)
    logits_ct_bytes = decode_b64(payload["logits_ciphertext_b64"])

    t_dec = time.perf_counter()
    logits_list = crypto.decrypt_logits(logits_ct_bytes)
    decrypt_ms = (time.perf_counter() - t_dec) * 1000.0

    logits = np.asarray(logits_list, dtype=np.float64)
    timings = {
        "encrypt": encrypt_ms,
        "network": net_ms,
        "edge": edge_ms,
        "decrypt": decrypt_ms,
        "e2e": encrypt_ms + http_rtt_ms + decrypt_ms,
    }
    return logits, timings, len(req_bytes), len(resp.content)


def _build_http_client(base_url: str, ca_cert: Path, timeout: float) -> httpx.Client:
    """Create a persistent httpx.Client configured for HTTPS (or HTTP fallback)."""
    if base_url.startswith("https://"):
        if not ca_cert.is_file():
            raise FileNotFoundError(
                f"CA certificate not found at {ca_cert}. Run scripts/gen_certs.sh first."
            )
        return httpx.Client(verify=str(ca_cert), timeout=timeout)
    return httpx.Client(timeout=timeout)


def _default_tag(mode: str, limit: int | None) -> str:
    """Resolve output filename tag without overwriting full subset results during debug runs."""
    base = "subset100" if mode == "plain_tls" else "cfg8192_subset100"
    return f"{base}_limit{limit}" if limit is not None else base


def run_experiment(
    mode: str,
    url: str = DEFAULT_SERVER_URL,
    ca_cert: str | Path = DEFAULT_CA_CERT,
    subset_path: str | Path = DEFAULT_SUBSET_PATH,
    poly_weights: str | Path = DEFAULT_POLY_WEIGHTS,
    output_dir: str | Path = DEFAULT_RESULTS_DIR,
    tag: str | None = None,
    limit: int | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
    ckks_config: CKKSConfig | None = None,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Execute M3 (plain_tls) or M4 (he) experiment and write BLUEPRINTv2 §3.4 JSON."""
    if mode not in {"plain_tls", "he"}:
        raise ValueError(f"Unsupported mode: {mode}")
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")

    base_url = url.rstrip("/")
    subset = load_test_subset(subset_path)
    images: torch.Tensor = subset["images"]
    labels: torch.Tensor = subset["labels"]
    seed = int(subset["seed"])
    if limit is not None:
        images = images[:limit]
        labels = labels[:limit]

    weights_path = Path(poly_weights)
    ref_logits = _compute_plain_poly_reference(weights_path, images)
    cfg = ckks_config or DEFAULT_CKKS_CONFIG

    own_client = http_client is None
    client = http_client or _build_http_client(base_url, Path(ca_cert), timeout)
    try:
        _preflight_health(client, base_url, weights_path)

        crypto: CKKSContextManager | None = None
        session_id = ""
        public_context_once = 0
        if mode == "he":
            crypto = CKKSContextManager(cfg)
            session_id, public_context_once = _register_he_session(client, base_url, crypto)

        all_logits: list[np.ndarray] = []
        timings_acc: dict[str, list[float]] = {
            "encrypt": [],
            "network": [],
            "edge": [],
            "decrypt": [],
            "e2e": [],
        }
        uplink_sizes: list[int] = []
        downlink_sizes: list[int] = []

        images_np = images.squeeze(1).cpu().numpy().astype(np.float32)
        for img_2d in images_np:
            if mode == "plain_tls":
                logits, timings, up_b, down_b = _infer_single_plain_tls(client, base_url, img_2d)
            else:
                assert crypto is not None
                logits, timings, up_b, down_b = _infer_single_he(
                    client, base_url, session_id, crypto, img_2d
                )
            all_logits.append(logits)
            for key, val in timings.items():
                timings_acc[key].append(val)
            uplink_sizes.append(up_b)
            downlink_sizes.append(down_b)
    finally:
        if own_client:
            client.close()

    logits_mat = np.stack(all_logits, axis=0)
    labels_np = labels.cpu().numpy()
    preds = np.argmax(logits_mat, axis=1)
    ref_preds = np.argmax(ref_logits, axis=1)
    abs_diff = np.abs(logits_mat - ref_logits)

    num_samples = int(len(labels_np))
    resolved_tag = tag or _default_tag(mode, limit)
    e2e_arr = np.asarray(timings_acc["e2e"], dtype=np.float64)

    ckks_params = (
        {
            "poly_modulus_degree": cfg.poly_modulus_degree,
            "coeff_mod_bit_sizes": list(cfg.coeff_mod_bit_sizes),
            "global_scale_bits": cfg.global_scale_bits,
        }
        if mode == "he"
        else None
    )

    result: dict[str, Any] = {
        "experiment_id": f"{mode}_{resolved_tag}_n{num_samples}",
        "mode": mode,
        "ckks_params": ckks_params,
        "dataset": {
            "split": "test_subset",
            "num_samples": num_samples,
            "seed": seed,
        },
        "metrics": {
            "top1_accuracy": round(float(np.mean(preds == labels_np)), 6),
            "argmax_match_rate_vs_plain_poly": round(float(np.mean(preds == ref_preds)), 6),
            "max_abs_logit_diff": round(float(np.max(abs_diff)), 6),
            "mean_abs_logit_diff": round(float(np.mean(abs_diff)), 6),
        },
        "latency_ms": {
            "end_to_end_mean": round(float(np.mean(e2e_arr)), 4),
            "end_to_end_p95": round(float(np.percentile(e2e_arr, 95)), 4),
            "client_encrypt_mean": round(float(np.mean(timings_acc["encrypt"])), 4),
            "network_roundtrip_mean": round(float(np.mean(timings_acc["network"])), 4),
            "edge_infer_mean": round(float(np.mean(timings_acc["edge"])), 4),
            "client_decrypt_mean": round(float(np.mean(timings_acc["decrypt"])), 4),
        },
        "communication_bytes": {
            "public_context_once": int(public_context_once),
            "uplink_payload_per_sample": int(round(float(np.mean(uplink_sizes)))),
            "downlink_payload_per_sample": int(round(float(np.mean(downlink_sizes)))),
        },
        "environment": get_environment_info(),
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{mode}_{resolved_tag}.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[{result['experiment_id']}] acc={result['metrics']['top1_accuracy']*100:.2f}% | "
        f"e2e={result['latency_ms']['end_to_end_mean']:.2f}ms "
        f"(p95={result['latency_ms']['end_to_end_p95']:.2f}ms) -> {out_file}"
    )
    return result


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for M3 (plain_tls) / M4 (he) client runner."""
    parser = argparse.ArgumentParser(description="Run TLS Client inference (plain_tls or he).")
    parser.add_argument("--mode", choices=["plain_tls", "he"], required=True)
    parser.add_argument("--url", default=DEFAULT_SERVER_URL)
    parser.add_argument("--ca-cert", type=Path, default=DEFAULT_CA_CERT)
    parser.add_argument("--subset-path", type=Path, default=DEFAULT_SUBSET_PATH)
    parser.add_argument("--poly-weights", type=Path, default=DEFAULT_POLY_WEIGHTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    run_experiment(
        mode=args.mode,
        url=args.url,
        ca_cert=args.ca_cert,
        subset_path=args.subset_path,
        poly_weights=args.poly_weights,
        output_dir=args.output_dir,
        tag=args.tag,
        limit=args.limit,
        timeout=args.timeout,
    )


if __name__ == "__main__":
    main()
