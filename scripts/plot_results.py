"""Plot a complete benchmark suite. Run from the repository root."""
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.7,<4"]
# ///
import argparse
from pathlib import Path

if __package__:
    from .validate_results import BYTES, MODES, STAGES, load
else:
    from validate_results import BYTES, MODES, STAGES, load


def collect(folder, source):
    rows = []
    for path in sorted(folder.glob("*.json")):
        if path.name.startswith("train_history_"):
            continue
        tagged = "mock" in path.stem.split("_")
        if tagged != (source == "mock"):
            continue
        row, = load(path)
        if tagged != ("mock" in row["experiment_id"].split("_")):
            raise ValueError(f"{path}: filename and experiment_id disagree on mock tag")
        rows.append(row)
    core = []
    for mode in MODES[:4]:
        selected = [r for r in rows if r["mode"] == mode and r["dataset"]["split"] == "test_subset"]
        if len(selected) != 1:
            raise ValueError(f"{mode}: expected one {source} subset result, found {len(selected)}")
        core.extend(selected)
    sweep = [r for r in rows if r["mode"] == "he_sweep"]
    if len(sweep) < 2:
        raise ValueError("he_sweep: at least two parameter configurations required")
    for group in (core, sweep):
        if any(r["dataset"] != group[0]["dataset"] for r in group):
            raise ValueError("Comparison requires matching split, seed and sample count")
    full = [r for r in rows if r["mode"] in MODES[:2] and r["dataset"]["split"] == "test_full"]
    return core, sweep, full


def generate(folder, output, source):
    core, sweep, full = collect(folder, source)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    prefix = "MOCK  |  " if source == "mock" else ""
    labels = MODES[:4]
    colors = ["#246995", "#D48628", "#347965", "#805895"]
    n = core[0]["dataset"]["num_samples"]

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(output / f"{source}_{name}.{ext}", dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    values = [100 * r["metrics"]["top1_accuracy"] for r in core]
    bars = ax.bar(labels, values, color=colors)
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set(title=f"{prefix}Top-1 accuracy  ·  n={n}", ylabel="Correct predictions (%)", ylim=(0, 108))
    if full:
        ax.table(cellText=[[r["mode"], r["dataset"]["num_samples"], f'{100*r["metrics"]["top1_accuracy"]:.2f}%'] for r in full],
                 colLabels=["Full test set", "Samples", "Top-1"], bbox=[0, -0.45, 1, 0.28])
    save(fig, "accuracy")

    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    bottom = [0.] * len(core)
    for key, label, color in zip(STAGES, ["Encrypt", "Network", "Inference (local / edge)", "Decrypt"], colors):
        times = [r["latency_ms"][key] for r in core]
        ax.barh(labels, times, left=bottom, color=color, label=label)
        bottom = [a + b for a, b in zip(bottom, times)]
    for key, marker in [("end_to_end_mean", "D"), ("end_to_end_p95", "|")]:
        ax.scatter([r["latency_ms"][key] for r in core], labels, marker=marker,
                   color="black", s=60, zorder=3, label=key.removeprefix("end_to_end_"))
    ax.set(title=f"{prefix}Latency per image  ·  n={n}", xlabel="Milliseconds")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    save(fig, "latency")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    fig.suptitle(prefix + "Communication cost and CKKS parameter comparison")
    for ax, key, title in zip(axes[0], BYTES, ["Session setup (once)", "Upload per image", "Download per image"]):
        values = [r["communication_bytes"][key] / 1024 for r in core[2:]]
        bars = ax.bar(labels[2:], values, color=colors[2:])
        ax.bar_label(bars, fmt="%.2g")
        ax.set(title=f"{title} · n={n}", ylabel="KiB")
        ax.margins(y=0.16)
    configs = [f'N={r["ckks_params"]["poly_modulus_degree"]}\nscale bits={r["ckks_params"]["global_scale_bits"]}' for r in sweep]
    columns = [
        ([sum(r["communication_bytes"][key] for key in BYTES[1:]) / 1024 for r in sweep], "Payload per image", "KiB"),
        ([r["latency_ms"]["end_to_end_mean"] for r in sweep], "Mean latency", "ms"),
        ([r["metrics"]["max_abs_logit_diff"] for r in sweep], "Maximum absolute error", "logit units"),
    ]
    for ax, (values, title, unit) in zip(axes[1], columns):
        bars = ax.bar(range(len(sweep)), values, color=colors[0])
        ax.set_xticks(range(len(sweep)), configs)
        ax.bar_label(bars, fmt="%.3g")
        ax.set(title=f'{title} · n={sweep[0]["dataset"]["num_samples"]}', ylabel=unit)
        ax.margins(y=0.16)
    save(fig, "communication")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["mock", "real"], required=True)
    parser.add_argument("--input", type=Path, default=Path("results/raw"))
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    try:
        generate(args.input, args.output, args.source)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
