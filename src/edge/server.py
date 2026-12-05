"""FastAPI HTTPS Edge Server for session registration and plaintext/HE inference.

Conforms to BLUEPRINTv2.md Section 2.1, 3.2, 3.3, and 7.1 (zero PyTorch dependency).
"""

from __future__ import annotations

import argparse
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator
from uuid import uuid4

import numpy as np
import tenseal as ts
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from numpy.lib.stride_tricks import sliding_window_view
from pydantic import AliasChoices, BaseModel, ConfigDict, Field
from safetensors.numpy import load_file

from src.he.codec import decode_b64, encode_b64
from src.he.edge_inferencer import EncryptedCNNInferencer

DEFAULT_WEIGHTS_PATH = Path("artifacts/model_poly.safetensors")
DEFAULT_SHA256_PATH = Path("artifacts/model_poly.sha256")
DEFAULT_CERT_PATH = Path("certs/edge.crt")
DEFAULT_KEY_PATH = Path("certs/edge.key")
DEFAULT_MAX_SESSIONS = 8
_INPUT_TOL = 1e-4


class HealthResponse(BaseModel):
    """Response schema for GET /health."""

    status: str
    model_sha256: str
    context_loaded: bool


class SessionRequest(BaseModel):
    """Request schema for POST /session accepting public_context (or alias)."""

    model_config = ConfigDict(populate_by_name=True)

    public_context: str = Field(
        ...,
        min_length=1,
        validation_alias=AliasChoices("public_context", "public_context_b64"),
    )


class SessionResponse(BaseModel):
    """Response schema for POST /session."""

    session_id: str


class InferPlainRequest(BaseModel):
    """Request schema for POST /infer/plain."""

    image_list: list[Any]


class InferPlainResponse(BaseModel):
    """Response schema for POST /infer/plain."""

    logits: list[float]
    edge_compute_ms: float


class InferHERequest(BaseModel):
    """Request schema for POST /infer/he."""

    session_id: str = Field(..., min_length=1)
    ciphertext_b64: str = Field(..., min_length=1)
    windows_nb: int = Field(..., gt=0)


class InferHEResponse(BaseModel):
    """Response schema for POST /infer/he."""

    logits_ciphertext_b64: str
    edge_compute_ms: float


@dataclass
class _SessionEntry:
    """In-memory verified public TenSEAL context paired with a per-session lock."""

    ctx: ts.Context
    lock: threading.Lock


class _PlainPolyNumpyInferencer:
    """Pure-NumPy Variant A PolyCNN forward runner (role-isolated from PyTorch)."""

    def __init__(self, weights_path: Path) -> None:
        tensors = load_file(str(weights_path))
        self._conv_w = tensors["conv1.weight"].reshape(4, 49).astype(np.float32, copy=False)
        self._conv_b = tensors["conv1.bias"].astype(np.float32, copy=False)
        self._fc1_w = tensors["fc1.weight"].astype(np.float32, copy=False)
        self._fc1_b = tensors["fc1.bias"].astype(np.float32, copy=False)
        self._fc2_w = tensors["fc2.weight"].astype(np.float32, copy=False)
        self._fc2_b = tensors["fc2.bias"].astype(np.float32, copy=False)

    def infer(self, image_2d: np.ndarray) -> list[float]:
        """Run Conv2d(k=7, s=3) -> x^2 -> FC1 -> x^2 -> FC2 on a (28, 28) float32 array."""
        patches = sliding_window_view(image_2d, (7, 7))[::3, ::3].reshape(64, 49)
        conv_out = self._conv_w @ patches.T + self._conv_b[:, None]
        x = conv_out.reshape(-1)
        x = x * x
        x = self._fc1_w @ x + self._fc1_b
        x = x * x
        logits = self._fc2_w @ x + self._fc2_b
        return logits.astype(float).tolist()


def _read_expected_sha256(sha256_path: Path) -> str:
    """Read and validate 64-char hex SHA-256 digest from disk."""
    if not sha256_path.is_file():
        raise FileNotFoundError(f"Model SHA-256 file not found: {sha256_path}")
    digest = sha256_path.read_text(encoding="utf-8").strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"Invalid SHA-256 digest format in {sha256_path}: '{digest}'")
    return digest


def _validate_plain_image(image_list: list[Any]) -> np.ndarray:
    """Validate image_list shape (28, 28) or (1, 28, 28), finiteness, and [-1, 1] bounds."""
    try:
        arr = np.asarray(image_list, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid image_list data: {exc}") from exc

    if arr.ndim == 3 and arr.shape == (1, 28, 28):
        arr = arr[0]
    elif arr.shape != (28, 28):
        raise HTTPException(
            status_code=422,
            detail=f"Expected image shape (28, 28) or (1, 28, 28), got {arr.shape}",
        )

    if not np.all(np.isfinite(arr)):
        raise HTTPException(status_code=422, detail="Image contains NaN or Inf values")

    min_val, max_val = float(arr.min()), float(arr.max())
    if min_val < -1.0 - _INPUT_TOL or max_val > 1.0 + _INPUT_TOL:
        raise HTTPException(
            status_code=422,
            detail=f"Image values must be within [-1.0, 1.0], got [{min_val:.4f}, {max_val:.4f}]",
        )
    return arr


def _store_session_lru(
    sessions: OrderedDict[str, _SessionEntry],
    lock: threading.Lock,
    max_sessions: int,
    ctx: ts.Context,
) -> str:
    """Register a verified public TenSEAL context under an LRU-bounded store."""
    session_id = str(uuid4())
    entry = _SessionEntry(ctx=ctx, lock=threading.Lock())
    with lock:
        if len(sessions) >= max_sessions:
            sessions.popitem(last=False)
        sessions[session_id] = entry
    return session_id


def _lookup_session_lru(
    sessions: OrderedDict[str, _SessionEntry],
    lock: threading.Lock,
    session_id: str,
) -> _SessionEntry:
    """Look up a registered session and mark it recently used."""
    with lock:
        entry = sessions.get(session_id)
        if entry is None:
            raise HTTPException(
                status_code=404,
                detail="Session not found; please register via POST /session",
            )
        sessions.move_to_end(session_id)
        return entry


def create_app(
    weights_path: str | Path = DEFAULT_WEIGHTS_PATH,
    sha256_path: str | Path = DEFAULT_SHA256_PATH,
    max_sessions: int = DEFAULT_MAX_SESSIONS,
) -> FastAPI:
    """Create FastAPI Edge Server app with startup SHA-256 weight verification."""
    if max_sessions < 1:
        raise ValueError(f"max_sessions must be >= 1, got {max_sessions}")

    resolved_weights = Path(weights_path)
    resolved_sha256 = Path(sha256_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if not resolved_weights.is_file():
            raise FileNotFoundError(f"Model weights file not found: {resolved_weights}")
        expected_sha256 = _read_expected_sha256(resolved_sha256)
        he_inferencer = EncryptedCNNInferencer(
            weights_path=resolved_weights,
            expected_sha256=expected_sha256,
        )
        plain_inferencer = _PlainPolyNumpyInferencer(resolved_weights)

        app.state.he_inferencer = he_inferencer
        app.state.plain_inferencer = plain_inferencer
        app.state.model_sha256 = he_inferencer.model_sha256
        app.state.sessions = OrderedDict()
        app.state.sessions_lock = threading.Lock()
        app.state.max_sessions = max_sessions
        yield
        with app.state.sessions_lock:
            app.state.sessions.clear()

    app = FastAPI(title="Edge Privacy-Preserving Inference Server", lifespan=lifespan)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        with request.app.state.sessions_lock:
            context_loaded = len(request.app.state.sessions) > 0
        return HealthResponse(
            status="ok",
            model_sha256=request.app.state.model_sha256,
            context_loaded=context_loaded,
        )

    @app.post("/session", response_model=SessionResponse)
    def register_session(payload: SessionRequest, request: Request) -> SessionResponse:
        try:
            ctx_bytes = decode_b64(payload.public_context)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            ctx = EncryptedCNNInferencer.load_public_context(ctx_bytes)
        except AssertionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid TenSEAL context payload: {exc}",
            ) from exc

        session_id = _store_session_lru(
            sessions=request.app.state.sessions,
            lock=request.app.state.sessions_lock,
            max_sessions=request.app.state.max_sessions,
            ctx=ctx,
        )
        return SessionResponse(session_id=session_id)

    @app.post("/infer/plain", response_model=InferPlainResponse)
    def infer_plain(payload: InferPlainRequest, request: Request) -> InferPlainResponse:
        image_2d = _validate_plain_image(payload.image_list)
        plain_inferencer: _PlainPolyNumpyInferencer = request.app.state.plain_inferencer

        t0 = time.perf_counter()
        logits = plain_inferencer.infer(image_2d)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return InferPlainResponse(logits=logits, edge_compute_ms=elapsed_ms)

    @app.post("/infer/he", response_model=InferHEResponse)
    def infer_he(payload: InferHERequest, request: Request) -> InferHEResponse:
        entry = _lookup_session_lru(
            sessions=request.app.state.sessions,
            lock=request.app.state.sessions_lock,
            session_id=payload.session_id,
        )
        try:
            ciphertext_bytes = decode_b64(payload.ciphertext_b64)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        he_inferencer: EncryptedCNNInferencer = request.app.state.he_inferencer
        try:
            with entry.lock:
                t0 = time.perf_counter()
                logits_ct_bytes = he_inferencer.infer(
                    public_context=entry.ctx,
                    ciphertext_bytes=ciphertext_bytes,
                    windows_nb=payload.windows_nb,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except AssertionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid ciphertext or HE inference input: {exc}",
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"HE inference failed: {exc}",
            ) from exc

        return InferHEResponse(
            logits_ciphertext_b64=encode_b64(logits_ct_bytes),
            edge_compute_ms=elapsed_ms,
        )

    return app


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for launching the Edge Server with Uvicorn."""
    parser = argparse.ArgumentParser(description="Run Edge Inference HTTPS Server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--sha256", type=Path, default=DEFAULT_SHA256_PATH)
    parser.add_argument("--ssl-certfile", type=Path, default=DEFAULT_CERT_PATH)
    parser.add_argument("--ssl-keyfile", type=Path, default=DEFAULT_KEY_PATH)
    parser.add_argument("--max-sessions", type=int, default=DEFAULT_MAX_SESSIONS)
    parser.add_argument(
        "--no-tls",
        action="store_true",
        help="Disable TLS and serve plain HTTP (emergency fallback only).",
    )
    return parser.parse_args()


def main() -> None:
    """Start single-worker Uvicorn server (single process keeps in-memory sessions)."""
    args = parse_args()
    app = create_app(
        weights_path=args.weights,
        sha256_path=args.sha256,
        max_sessions=args.max_sessions,
    )
    ssl_kwargs: dict[str, str] = {}
    if not args.no_tls:
        if not args.ssl_certfile.is_file() or not args.ssl_keyfile.is_file():
            raise FileNotFoundError(
                f"TLS cert/key not found ({args.ssl_certfile}, {args.ssl_keyfile}). "
                "Run scripts/gen_certs.sh first or pass --no-tls."
            )
        ssl_kwargs = {
            "ssl_certfile": str(args.ssl_certfile),
            "ssl_keyfile": str(args.ssl_keyfile),
        }

    uvicorn.run(app, host=args.host, port=args.port, workers=1, **ssl_kwargs)


if __name__ == "__main__":
    main()
