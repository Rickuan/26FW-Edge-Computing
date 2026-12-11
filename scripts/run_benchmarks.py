"""Run the team's M1–M5 CLI entry points in one local benchmark session."""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import ssl
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
from urllib.request import urlopen

if __package__:
    from .validate_results import load
else:
    from validate_results import load

ROOT = Path(__file__).resolve().parents[1]
SUBSET = Path("data/test_subset_100.pt")
POLY = Path("artifacts/model_poly.safetensors")
RELU = Path("artifacts/model_relu.safetensors")
SUBSET_SIZE = 100
# B5 selects each configuration by tag. Validate the parameters recorded in its JSON.
SWEEP_CONFIGS = {
    "cfg8192_s24": (8192, 24, (30, 24, 24, 24, 24, 24, 24, 30)),
    "cfg8192_s26": (8192, 26, (31, 26, 26, 26, 26, 26, 26, 31)),
    "cfg16384_s26": (16384, 26, (40, 26, 26, 26, 26, 26, 26, 40)),
    "cfg16384_s30": (16384, 30, (40, 30, 30, 30, 30, 30, 30, 40)),
}


@dataclass(frozen=True)
class Step:
    mode: str
    split: str
    args: tuple


def steps(core_only, url, ca_cert):
    for mode in ("plain", "plain_poly"):
        for split in ("full", "subset"):
            yield Step(mode, "test_" + split, ("src.cloud.eval_plain", "--mode", mode, "--split", split))
    for mode in ("plain_tls", "he"):
        yield Step(mode, "test_subset", ("src.client.run_client", "--mode", mode, "--url", url,
                                         "--ca-cert", str(ca_cert)))
    if not core_only:
        yield Step("he_sweep", "test_subset", ("scripts.run_he_sweep", "--num-samples",
                                              str(SUBSET_SIZE), "--tags", *SWEEP_CONFIGS))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_results(folder, step):
    files = sorted(folder.glob("*.json"))
    sweep = step.mode == "he_sweep"
    expected_files = len(SWEEP_CONFIGS) if sweep else 1
    if len(files) != expected_files:
        raise ValueError(f"{step.mode}: unexpected JSON count {len(files)}")
    configs = set()
    for file in files:
        row, = load(file)
        data = row["dataset"]
        if row["mode"] != step.mode or data["split"] != step.split or data["seed"] != 42:
            raise ValueError(f"{file.name}: unexpected mode, split or seed")
        if not file.stem.startswith(step.mode + "_") or "mock" in (file.stem + "_" + row["experiment_id"]).split("_"):
            raise ValueError(f"{file.name}: expected a formal {step.mode} result")
        if step.split == "test_subset" and data["num_samples"] != SUBSET_SIZE:
            raise ValueError(f"{file.name}: expected {SUBSET_SIZE} samples")
        if sweep:
            params = row["ckks_params"]
            configs.add((params["poly_modulus_degree"], params["global_scale_bits"],
                         tuple(params["coeff_mod_bit_sizes"])))
    if sweep and configs != set(SWEEP_CONFIGS.values()):
        raise ValueError("he_sweep: expected the four B5 CKKS configurations")
    return files


def execute(plan, output, metadata, invoke=subprocess.run):
    output.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("run_%Y%m%d_%H%M%S_"), dir=output))
    record = run_dir / "metadata" / "run.json"
    record.parent.mkdir()
    print(f"Results: {run_dir}", flush=True)
    metadata.update(status="running", completed=[])

    def save():
        tmp = record.with_suffix(".tmp")
        tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        tmp.replace(record)

    save()
    try:
        for step in plan:
            metadata["step"] = f"{step.mode}/{step.split}"
            save()
            print(metadata["step"], flush=True)
            with tempfile.TemporaryDirectory(dir=run_dir) as tmp:
                invoke([sys.executable, "-m", *step.args, "--output-dir", tmp], cwd=ROOT, check=True)
                files = check_results(Path(tmp), step)
                for file in files:
                    if (run_dir / file.name).exists():
                        raise ValueError(f"Duplicate result name: {file.name}")
                for file in files:
                    file.rename(run_dir / file.name)
                metadata["completed"].extend(file.name for file in files)
        metadata["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        metadata.update(status="failed", error=str(exc))
        raise
    finally:
        save()
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-only", action="store_true", help="Run M1–M4 only")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without running experiments")
    parser.add_argument("--url", default="https://localhost:8443")
    parser.add_argument("--ca-cert", type=Path, default=ROOT / "certs/edge.crt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/raw")
    args = parser.parse_args()
    parsed = urlsplit(args.url)
    if parsed.scheme != "https" or not parsed.hostname:
        parser.error("--url must be an HTTPS Edge URL")
    plan = list(steps(args.core_only, args.url, args.ca_cert.resolve()))
    has_sweep = (ROOT / "scripts/run_he_sweep.py").is_file()
    if args.dry_run:
        for step in plan:
            print(subprocess.list2cmdline([sys.executable, "-m", *step.args, "--output-dir", "<stage-dir>"]))
        if not args.core_only and not has_sweep:
            print("M5 pending: scripts/run_he_sweep.py is missing. Use --core-only for M1-M4.")
        return
    if not args.core_only and not has_sweep:
        parser.error("M5 entry point scripts/run_he_sweep.py is missing. Use --core-only for M1-M4.")
    try:
        if not args.ca_cert.is_file():
            raise ValueError(f"Missing CA certificate: {args.ca_cert}")
        hashes = {str(path): digest(ROOT / path) for path in (POLY, RELU, SUBSET)}
        if hashes[str(POLY)] != (ROOT / POLY.with_suffix(".sha256")).read_text().strip().lower():
            raise ValueError("model_poly SHA-256 mismatch")
        tls = ssl.create_default_context(cafile=str(args.ca_cert))
        with urlopen(args.url.rstrip("/") + "/health", context=tls, timeout=10) as response:
            health = json.load(response)
        if health.get("status") != "ok" or health.get("model_sha256") != hashes[str(POLY)]:
            raise ValueError("Edge health or model SHA-256 mismatch")
        metadata = dict(started_utc=datetime.now(timezone.utc).isoformat(), url=args.url,
                        scope="M1-M4" if args.core_only else "M1-M5", input_sha256=hashes,
                        python_version=platform.python_version(), cpu_model=platform.processor() or platform.machine(),
                        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
        execute(plan, args.output_dir.resolve(), metadata)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
