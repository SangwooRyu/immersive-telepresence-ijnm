"""Visualize the QoE curves fitted from the configured PSNR profiles.

Usage:
    conda run -n vv-sim python -m simulation.profiles.visualize_qoe
    conda run -n vv-sim python -m simulation.profiles.visualize_qoe --avatar-id id3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.config import DEFAULT_RUNTIME_CONFIG_PATH, load_yaml_config
from simulation.qoe_manager import QoEModelManager


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot raw PSNR values and their fitted QoE curves.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_RUNTIME_CONFIG_PATH,
        help="YAML configuration containing simulation.qoe settings.",
    )
    parser.add_argument(
        "--avatar-id",
        help="Avatar ID to visualize (for example, id3). Defaults to all configured avatars.",
    )
    parser.add_argument(
        "--max-iteration",
        type=int,
        help="Maximum iteration to display; fitting still uses the full profile.",
    )
    return parser.parse_args()


def _project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _plot_curve(curve, metric: str, output: Path, max_iteration: int | None) -> None:
    import matplotlib.pyplot as plt

    # Keep typography, line widths, grid, and shared legend consistent with
    # simulation.analysis.plot_fidelity_psnr.
    plt.rcParams.update({
        "font.size": 14,
        "axes.labelsize": 15,
        "axes.titlesize": 16,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 13,
    })
    figure, axis = plt.subplots(figsize=(4.33, 3.5))
    plot_end = curve.iters[-1] if max_iteration is None else min(
        float(max_iteration), float(curve.iters[-1])
    )
    if plot_end < curve.iters[0]:
        raise ValueError(
            f"max iteration {max_iteration} is before {curve.seq_name}'s first iteration"
        )
    visible = curve.iters <= plot_end
    fit_iterations = np.linspace(curve.iters[0], plot_end, num=1000)
    axis.plot(
        fit_iterations,
        curve.evaluate(fit_iterations),
        color="red",
        linestyle="-",
        linewidth=1.8,
        label="fitted QoE model",
        zorder=3,
    )
    axis.plot(
        curve.iters[visible],
        curve.raw_values[visible],
        color="blue",
        linestyle="--",
        linewidth=1.8,
        label=f"actual {metric}",
        zorder=2,
    )
    axis.set_title(curve.seq_name)
    axis.set_xlabel("Iteration")
    axis.set_ylabel(f"{metric} (dB)" if metric == "PSNR" else metric)
    axis.grid(True, alpha=0.3)

    handles, labels = axis.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.03),
    )
    figure.subplots_adjust(left=0.20, bottom=0.26)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main() -> None:
    args = _parse_args()
    cfg = load_yaml_config(args.config)
    manager = QoEModelManager(cfg)
    if not manager.curves:
        model_root = cfg["simulation"]["qoe"]["model_root"]
        raise ValueError(f"no QoE model profiles found in {model_root!r}")

    curves = manager.curves
    if args.avatar_id:
        curves = [curve for curve in curves if curve.seq_name == args.avatar_id]
        if not curves:
            available = ", ".join(curve.seq_name for curve in manager.curves)
            raise ValueError(
                f"unknown avatar ID {args.avatar_id!r}; available IDs: {available}"
            )

    print(f"config: {_project_path(args.config)}")
    print(f"QoE model root: {manager.model_root}")
    print(f"fit type: {manager.fit_type}")
    model_root = _project_path(Path(manager.model_root))
    metric = manager.metric.upper()
    for curve in curves:
        output = model_root / f"qoe_fit_{curve.seq_name}.png"
        _plot_curve(curve, metric, output, args.max_iteration)
        print(f"wrote {output}")


if __name__ == "__main__":
    main()
