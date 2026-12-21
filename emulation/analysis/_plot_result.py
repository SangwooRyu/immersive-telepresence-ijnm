"""Shared FPS, latency, and PSNR bar plots for policy summary CSVs."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


POLICIES = (
    "all-local", "self-edge", "peer-edge", "pers-edge", "all-edge",
    "rule-based", "drl-psnr-h",
)
POLICY_LABELS = {
    "all-local": "All-local",
    "self-edge": "Self-edge",
    "peer-edge": "Peer-edge",
    "pers-edge": "Pers-edge",
    "all-edge": "All-edge",
    "rule-based": "Rule-based",
    "drl-psnr-h": "DRL",
}
COLORS = ("black", "#4a7bb7", "#2a9d8f", "#9b59b6", "#f77f00", "#7f8c8d", "#e63946")
HATCHES = ("", "///", "\\\\\\", "|||", "---", "xxx", "...")
METRICS = (
    ("FPS", "mean_rendering_fps", "FPS"),
    ("E2E Latency", "mean_e2e_latency_ms", "Latency (ms)"),
    ("Last-20s PSNR", "mean_psnr_last_20s", "PSNR (dB)"),
)


def _number(row: dict[str, str], field: str) -> float:
    try:
        value = float(row.get(field, ""))
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def _load_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"policy", *(f"{key}_mean" for _, key, _ in METRICS)}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing policy summary columns: {', '.join(sorted(missing))}")
        rows = {}
        for row in reader:
            policy = row.get("policy")
            if not policy:
                continue
            if policy in rows:
                raise ValueError(f"{path}: duplicate policy {policy!r}; use an aggregated policy_summary.csv")
            rows[policy] = row
    # Preserve all seven positions even when a policy has no measurements.
    return {policy: rows.get(policy, {"policy": policy}) for policy in POLICIES}


def plot(input_path: Path, output_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    rows = _load_rows(input_path)
    with plt.rc_context({
        "font.size": 14,
        "axes.labelsize": 15,
        "axes.titlesize": 16,
        "xtick.labelsize": 12,
        "ytick.labelsize": 13,
    }):
        figure, axes = plt.subplots(1, 3, figsize=(16, 4))
        try:
            x = list(range(len(POLICIES)))
            for axis, (metric_title, key, ylabel) in zip(axes, METRICS):
                values = [_number(rows[policy], f"{key}_mean") for policy in POLICIES]
                stds = [_number(rows[policy], f"{key}_std") for policy in POLICIES]
                heights = [value if math.isfinite(value) else 0.0 for value in values]
                errors = [max(0.0, std) if math.isfinite(std) else 0.0 for std in stds]
                bars = axis.bar(
                    x, heights, yerr=errors, capsize=3, color="white",
                    edgecolor=COLORS, linewidth=1.5,
                    error_kw={"elinewidth": 1.0, "ecolor": "#444444"},
                )
                for bar, hatch, value in zip(bars, HATCHES, values):
                    bar.set_hatch(hatch)
                    if not math.isfinite(value):
                        axis.annotate("N/A", (bar.get_x() + bar.get_width() / 2, 0),
                                      xytext=(0, 4), textcoords="offset points",
                                      ha="center", va="bottom", fontsize=10)
                tops = [height + error for height, error in zip(heights, errors)]
                axis.set_ylim(bottom=0, top=max(tops) * 1.18 if max(tops) > 0 else 1)
                axis.set_title(metric_title)
                axis.set_ylabel(ylabel)
                axis.set_xticks(x, [POLICY_LABELS[policy] for policy in POLICIES],
                                rotation=30, ha="right")
                axis.grid(axis="y", alpha=0.3)
                axis.set_axisbelow(True)
                axis.spines["top"].set_visible(False)
                axis.spines["right"].set_visible(False)
            figure.subplots_adjust(wspace=0.32, bottom=0.27)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(output_path, dpi=160, bbox_inches="tight")
        finally:
            plt.close(figure)
    print(f"read {input_path}")
    print(f"wrote {output_path}")


def main(default_input: Path, default_output: Path, title: str) -> None:
    parser = argparse.ArgumentParser(description=f"Plot {title.lower()} results")
    parser.add_argument("--input", type=Path, default=default_input, help="aggregated policy summary CSV")
    parser.add_argument("--output", type=Path, default=default_output, help="output image path")
    args = parser.parse_args()
    try:
        plot(args.input, args.output, title)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
