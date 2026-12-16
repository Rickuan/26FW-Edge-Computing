"""Show one EMNIST prediction over HTTPS. Run as python -m scripts.demo_cli."""
import argparse
import base64
from pathlib import Path
from string import ascii_uppercase
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np

def infer_sample(client, url, session_id, crypto, image, notify=lambda *args, **kwargs: None):
    started = perf_counter()
    ciphertext, windows = crypto.encrypt_image(image)
    encrypted = perf_counter()
    print(f"CKKS input: {len(ciphertext):,} bytes | first 64 bytes (hex):")
    print(ciphertext[:64].hex(), flush=True)
    notify("transfer", ciphertext_bytes=len(ciphertext), hex=ciphertext[:64].hex(),
           encrypt_ms=(encrypted - started) * 1000)
    sent = perf_counter()
    response = client.post(f"{url}/infer/he", json={
        "session_id": session_id, "ciphertext_b64": base64.b64encode(ciphertext).decode("ascii"), "windows_nb": windows,
    })
    received = perf_counter()
    response.raise_for_status()
    payload = response.json()
    reply = base64.b64decode(payload["logits_ciphertext_b64"], validate=True)
    notify("decrypt", reply_bytes=len(reply), http_ms=(received - sent) * 1000,
           upload_bytes=len(response.request.content), download_bytes=len(response.content),
           edge_ms=payload["edge_compute_ms"])
    decrypt_start = perf_counter()
    logits = crypto.decrypt_logits(reply)
    decrypt_ms = (perf_counter() - decrypt_start) * 1000
    encrypt_ms = (encrypted - started) * 1000
    http_ms = (received - sent) * 1000
    print(f"Encrypt {encrypt_ms:.1f} ms | HTTPS round trip {http_ms:.1f} ms "
          f"(Edge {payload['edge_compute_ms']:.1f} ms) | decrypt {decrypt_ms:.1f} ms")
    print(f"Inference stages total: {encrypt_ms + http_ms + decrypt_ms:.1f} ms")
    notify("timing", decrypt_ms=decrypt_ms, total_ms=encrypt_ms + http_ms + decrypt_ms)
    return logits


def prediction_summary(logits, reference):
    scores = np.asarray(logits, dtype=float)
    plain = np.asarray(reference, dtype=float)
    if any(v.shape != (26,) or not np.isfinite(v).all() for v in (scores, plain)):
        raise ValueError("Expected 26 finite logits from each model")
    weights = np.exp(scores - scores.max())
    probabilities = weights / weights.sum()
    ranking = np.argsort(-scores, kind="stable")[:3]
    baseline = int(plain.argmax())
    return dict(prediction=ascii_uppercase[ranking[0]], plain=ascii_uppercase[baseline],
                match=bool(ranking[0] == baseline), error=float(abs(scores - plain).max()),
                top=[(ascii_uppercase[i], float(probabilities[i])) for i in ranking])


def show_prediction(logits, reference):
    result = prediction_summary(logits, reference)
    print("HE top-3:", ", ".join(f"{letter} {prob:.2%}" for letter, prob in result["top"]))
    print(f"Prediction: {result['prediction']} | plain_poly: {result['plain']} "
          f"| match: {result['match']} | max absolute logit error: {result['error']:.6f}")


def select_sample(subset, index):
    if not 0 <= index < len(subset["images"]):
        raise ValueError(f"Index must be between 0 and {len(subset['images']) - 1}")
    return subset["images"][index:index + 1], int(subset["labels"][index])


def run(args):
    from src.client import run_client as runner
    from src.cloud.dataset import label_to_char, load_test_subset, render_ascii_image
    from src.he.client_crypto import CKKSContextManager

    url = args.url.rstrip("/")
    if urlsplit(url).scheme != "https" or not urlsplit(url).hostname:
        raise ValueError("Provide an HTTPS Edge URL")
    batch, label = select_sample(load_test_subset(args.subset), args.index)
    image = batch[0]
    print(f"EMNIST sample {args.index} | true letter: {label_to_char(label)}")
    print(render_ascii_image(image), flush=True)
    reference = runner._compute_plain_poly_reference(args.weights, batch)[0]
    with runner._build_http_client(url, args.ca_cert, args.timeout) as client:
        runner._preflight_health(client, url, args.weights)
        started = perf_counter()
        crypto = CKKSContextManager()
        session, _ = runner._register_he_session(client, url, crypto)
        print(f"CKKS setup and HTTPS session: {(perf_counter()-started)*1000:.1f} ms")
        logits = infer_sample(client, url, session, crypto, image)
    show_prediction(logits, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--url", default="https://localhost:8443")
    parser.add_argument("--ca-cert", type=Path, default=Path("certs/edge.crt"))
    parser.add_argument("--subset", type=Path, default=Path("data/test_subset_100.pt"))
    parser.add_argument("--weights", type=Path, default=Path("artifacts/model_poly.safetensors"))
    parser.add_argument("--timeout", type=float, default=60.)
    args = parser.parse_args()
    try:
        import httpx
        try:
            run(args)
        except httpx.HTTPError as exc:
            parser.exit(1, f"HTTPS request failed: {exc}\n")
    except (ImportError, OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Demo failed: {exc}\n")


if __name__ == "__main__":
    main()
