"""Plot per-client peer PSNR over time for simulation and emulation runs."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


# Usage:
# 1) Generate simulation telemetry first:
#    conda run -n vv-sim python -m simulation.analysis.analyze_fidelity --policies self-edge --repeats 3 --metrics-root runs/simulation/fidelity_metrics/<simulation-run>
# 2) Set the paths below.  For repeat 1, the simulation path is:
#    runs/simulation/fidelity_metrics/<simulation-run>/self-edge/repeat-1
# 3) Run this script:
#    conda run -n vv-sim python -m simulation.analysis.plot_fidelity_psnr
#
# Edit these four values before plotting a new run.

# Run python -m simulation.analysis.analyze_fidelity --policies all-local --repeats 3 --metrics-root runs/simulation/fidelity_metrics/exp-0_20260826_025022_725
POLICY = "all-local"
SIMULATION_METRICS = Path(f"runs/simulation/fidelity_metrics/exp-0_20260826_025022_725/{POLICY}/repeat-1")
EMULATION_METRICS = Path(f"runs/emulation/{POLICY}/exp-0_20260826_025022_725")

# Run python -m simulation.analysis.analyze_fidelity --policies all-edge --repeats 3 --metrics-root runs/simulation/fidelity_metrics/exp-0_20260826_032434_952
# POLICY = "all-edge"
# SIMULATION_METRICS = Path(f"runs/simulation/fidelity_metrics/exp-0_20260826_032434_952/{POLICY}/repeat-1")
# EMULATION_METRICS = Path(f"runs/emulation/{POLICY}/exp-0_20260826_032434_952")

# Run python -m simulation.analysis.analyze_fidelity --policies pers-edge --repeats 3 --metrics-root runs/simulation/fidelity_metrics/exp-0_20260826_031622_351
# POLICY = "pers-edge"
# SIMULATION_METRICS = Path(f"runs/simulation/fidelity_metrics/exp-0_20260826_031622_351/{POLICY}/repeat-1")
# EMULATION_METRICS = Path(f"runs/emulation/{POLICY}/exp-0_20260826_031622_351")

OUTPUT = Path(f"runs/simulation/psnr_over_time_{POLICY}.png")


def _client_key(value: object) -> str:
    value = str(value)
    return value.removeprefix("client-")


def _metrics_path(value: Path, policy: str) -> Path:
    if value.is_file():
        return value
    direct = value / "metrics.jsonl"
    if direct.is_file():
        return direct
    candidates = sorted((value / policy).glob("*/metrics.jsonl"))
    if not candidates:
        raise FileNotFoundError(
            f"no metrics.jsonl found for policy {policy!r} below {value}"
        )
    return candidates[-1]


def _load_psnr(path: Path) -> dict[str, list[tuple[float, float]]]:
    """Return source client -> [(relative time sec, PSNR dB)]."""
    records = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                records.append(json.loads(line))
    first_timestamp = min(
        float(record.get("timestamp_ms", 0.0) or 0.0) for record in records
    ) if records else 0.0
    values = defaultdict(list)
    for record in records:
        telemetry = dict(record.get("telemetry", record))
        time_sec = (
            float(record.get("timestamp_ms", telemetry.get("timestamp_ms", 0.0)) or 0.0)
            - first_timestamp
        ) / 1000.0
        for peer_id, raw_peer in dict(telemetry.get("peer", {})).items():
            peer = dict(raw_peer)
            if float(peer.get("psnr_sample_count", 0.0) or 0.0) <= 0.0:
                continue
            values[_client_key(peer_id)].append(
                (time_sec, float(peer.get("qc_psnr_avg", 0.0) or 0.0))
            )
    return dict(values)


def _average_source_psnr(
    values: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Average receivers' PSNR for one source in each telemetry time bin."""
    bins = defaultdict(list)
    for time_sec, psnr in values:
        # Client telemetry timestamps are not identical.  A 100 ms bin aligns
        # the corresponding one-second windows without hiding real trends.
        time_bin = round(time_sec, 1)
        bins[time_bin].append(psnr)
    return [
        (time_sec, sum(samples) / len(samples))
        for time_sec, samples in sorted(bins.items())
    ]


def main() -> None:
    import matplotlib.pyplot as plt

    simulation_path = _metrics_path(SIMULATION_METRICS, POLICY)
    emulation_path = _metrics_path(EMULATION_METRICS, POLICY)
    simulation = _load_psnr(simulation_path)
    emulation = _load_psnr(emulation_path)
    # Keep a fixed three-panel layout so figures are directly usable in the
    # paper, even when one source has no valid samples in a short run.
    sources = ["0", "1", "2"]
    if not any(source in simulation or source in emulation for source in sources):
        raise ValueError("no PSNR samples found in either metrics file")

    plt.rcParams.update({
        "font.size": 14,
        "axes.labelsize": 15,
        "axes.titlesize": 16,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 13,
    })
    figure, axes = plt.subplots(
        1, 3, figsize=(13, 3.5), squeeze=False, sharey=True,
    )
    avatar_labels = {"0": "Client 0 (id1)", "1": "Client 1 (id3)", "2": "Client 2 (id4)"}
    legend_handles = []
    legend_labels = []
    for index, source_id in enumerate(sources):
        axis = axes[0][index]
        if source_id in simulation:
            x, y = zip(*_average_source_psnr(simulation[source_id]))
            axis.plot(
                x, y, color="red", linestyle="-", linewidth=1.8,
                label="simulation",
            )
        if source_id in emulation:
            x, y = zip(*_average_source_psnr(emulation[source_id]))
            axis.plot(
                x, y, color="blue", linestyle="--", linewidth=1.8,
                label="emulation",
            )
        axis.set_title(avatar_labels[source_id])
        axis.set_xlabel("Time (s)")
        if index == 0:
            axis.set_ylabel("PSNR (dB)")
        axis.grid(True, alpha=0.3)
        handles, labels = axis.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            if label not in legend_labels:
                legend_handles.append(handle)
                legend_labels.append(label)
    figure.legend(
        legend_handles, legend_labels, loc="lower center", ncol=2,
        frameon=False, bbox_to_anchor=(0.5, -0.03),
    )
    figure.subplots_adjust(wspace=0.28, bottom=0.26)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=160)
    print(f"simulation metrics: {simulation_path}")
    print(f"emulation metrics: {emulation_path}")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
