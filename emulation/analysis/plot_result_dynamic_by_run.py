"""Plot dynamic policy metrics by run number from analyze_policy --by-run CSVs."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from emulation.analysis._plot_result import COLORS, POLICIES as ALL_POLICIES, POLICY_LABELS, _number


POLICIES = ("peer-edge", "all-edge", "rule-based", "drl-psnr-h")
MARKERS = ("o", "s", "^", "D")
METRICS = (
    ("FPS", "mean_rendering_fps", "FPS"),
    ("E2E Latency", "mean_e2e_latency_ms", "Latency (ms)"),
    ("p95 E2E Latency", "p95_window_e2e_latency_ms", "Latency (ms)"),
)
DEFAULT_ROOT = Path("runs/emulation/ijnm-rev/dynamic/analysis")


def _load_rows(path: Path) -> dict[str, dict[int, dict[str, str]]]:
    rows: dict[str, dict[int, dict[str, str]]] = {policy: {} for policy in POLICIES}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"policy", "run_number", *(key for _, key, _ in METRICS)}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing by-run columns: {', '.join(sorted(missing))}; "
                             "use analyze_policy --by-run")
        for row in reader:
            policy = row.get("policy")
            if policy not in rows:
                continue
            try:
                run_number = int(row["run_number"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: invalid run_number") from exc
            if run_number < 1:
                raise ValueError(f"{path}:{reader.line_num}: run_number must be positive")
            if run_number in rows[policy]:
                raise ValueError(f"{path}: duplicate run {run_number} for policy {policy!r}")
            rows[policy][run_number] = row
    missing_policies = [policy for policy in POLICIES if not rows[policy]]
    if missing_policies:
        raise ValueError(f"{path}: no runs for policies: {', '.join(missing_policies)}")
    return rows


def plot(input_path: Path, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    rows = _load_rows(input_path)
    run_numbers = sorted({number for runs in rows.values() for number in runs})
    with plt.rc_context({
        "font.size": 14,
        "axes.labelsize": 15,
        "axes.titlesize": 16,
        "xtick.labelsize": 12,
        "ytick.labelsize": 13,
    }):
        figure, axes = plt.subplots(1, 3, figsize=(16, 4))
        try:
            for axis, (title, key, ylabel) in zip(axes, METRICS):
                for policy, marker in zip(POLICIES, MARKERS):
                    values = [_number(rows[policy].get(number, {}), key) for number in run_numbers]
                    axis.plot(
                        run_numbers, values, linestyle="--", marker=marker,
                        color=COLORS[ALL_POLICIES.index(policy)], linewidth=1.5,
                        markersize=6, label=POLICY_LABELS[policy],
                    )
                axis.set_title(title)
                axis.set_xlabel("Evaluation Run")
                axis.set_ylabel(ylabel)
                axis.set_xticks(run_numbers)
                axis.set_ylim(bottom=0)
                if not any(math.isfinite(_number(row, key))
                           for runs in rows.values() for row in runs.values()):
                    axis.set_ylim(0, 1)
                    axis.text(0.5, 0.5, "N/A", transform=axis.transAxes, ha="center", va="center")
                axis.grid(axis="y", alpha=0.3)
                axis.set_axisbelow(True)
                axis.spines["top"].set_visible(False)
                axis.spines["right"].set_visible(False)
            handles, labels = axes[0].get_legend_handles_labels()
            figure.legend(handles, labels, loc="lower center", ncol=len(POLICIES), frameon=False)
            figure.subplots_adjust(wspace=0.32, bottom=0.27)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(output_path, dpi=160, bbox_inches="tight")
        finally:
            plt.close(figure)
    print(f"read {input_path}")
    print(f"wrote {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_ROOT / "policy_run_summary.csv",
                        help="policy run summary CSV from analyze_policy --by-run")
    parser.add_argument("--output", type=Path,
                        default=Path("runs/emulation/ijnm-rev/analysis/result_dynamic_by_run.png"),
                        help="output image path")
    args = parser.parse_args()
    try:
        plot(args.input, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
