"""Client package for TLS plaintext and CKKS encrypted inference benchmarking."""

from __future__ import annotations

from typing import Any

__all__ = ["run_experiment"]


def __getattr__(name: str) -> Any:
    if name == "run_experiment":
        from src.client.run_client import run_experiment

        return run_experiment
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
