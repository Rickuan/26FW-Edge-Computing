"""Local D2 web console. Start the HTTPS Edge first, then python -m scripts.demo_web."""
import json
import logging
from pathlib import Path
from queue import Queue
from threading import Lock, Thread
from time import perf_counter

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from scripts.demo_cli import infer_sample, prediction_summary, select_sample
from src.client import run_client as runner
from src.cloud.dataset import label_to_char, load_test_subset
from src.he.client_crypto import CKKSContextManager

ASSETS = Path(__file__).with_name("demo_web_assets")


def run_sample(subset, index, notify):
    url = runner.DEFAULT_SERVER_URL
    batch, label = select_sample(subset, index)
    notify("preflight")
    with runner._build_http_client(url, runner.DEFAULT_CA_CERT, runner.DEFAULT_TIMEOUT_S) as client:
        runner._preflight_health(client, url, runner.DEFAULT_POLY_WEIGHTS)
        reference = runner._compute_plain_poly_reference(runner.DEFAULT_POLY_WEIGHTS, batch)[0]
        notify("plain_send")
        scores, timings, up, down = runner._infer_single_plain_tls(
            client, url, batch[0, 0].cpu().numpy())
        notify("plain_done", prediction=label_to_char(int(scores.argmax())),
               upload_bytes=up, download_bytes=down, edge_ms=timings["edge"],
               total_ms=timings["e2e"])
        notify("setup")
        started = perf_counter()
        crypto = CKKSContextManager()
        session, _ = runner._register_he_session(client, url, crypto)
        notify("encrypt", setup_ms=(perf_counter() - started) * 1000)
        logits = infer_sample(client, url, session, crypto, batch[0], notify)
    result = prediction_summary(logits, reference)
    notify("result", **result, correct=result["prediction"] == label_to_char(label))


def create_app(subset=None, infer=run_sample):
    app = FastAPI(docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
    subset = load_test_subset() if subset is None else subset
    lock = Lock()

    @app.get("/api/samples")
    def samples():
        return [{"label": label_to_char(int(label)),
                 "pixels": ((image.squeeze().clamp(-1, 1) + 1) * 127.5).round().byte().flatten().tolist()}
                for image, label in zip(subset["images"], subset["labels"])]

    @app.post("/api/run/{index}")
    def run(index: int, request: Request):
        if request.headers.get("origin") not in (None, str(request.base_url).rstrip("/")):
            raise HTTPException(403, "請從本機展示頁面執行")
        if not 0 <= index < len(subset["images"]):
            raise HTTPException(404, "找不到這張圖片")
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "另一筆推論正在執行")
        events = Queue()

        def notify(stage, **data):
            events.put(json.dumps(dict(stage=stage, **data), allow_nan=False) + "\n")

        def worker():
            try:
                infer(subset, index, notify)
            except Exception as exc:
                logging.exception("D2 inference failed")
                notify("failed", message=str(exc)[:450])
            finally:
                lock.release()
                events.put(None)

        Thread(target=worker, daemon=True).start()
        return StreamingResponse(iter(events.get, None), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store"})

    app.mount("/", StaticFiles(directory=ASSETS, html=True), name="console")
    return app


if __name__ == "__main__":
    uvicorn.run(create_app(), host="127.0.0.1", port=8765)
