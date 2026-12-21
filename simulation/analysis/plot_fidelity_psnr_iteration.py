"""Plot one source client's averaged peer PSNR by personalization iteration.

This is a variant of ``plot_fidelity_psnr``.  The original script is kept
unchanged and uses time on the x-axis; this script uses the source client's
personalization iteration instead.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from simulation.analysis.plot_fidelity_psnr import (
    _average_source_psnr,
    _client_key,
    _metrics_path,
)


# Edit these settings for a new comparison.
POLICY = "all-local"
SOURCE_FILTER = "2"  # source client-2; set to None to plot every source
SIMULATION_METRICS = Path(
    f"runs/simulation/fidelity_metrics/exp-0_20260826_025022_725/{POLICY}/repeat-1"
)
EMULATION_METRICS = Path(f"runs/emulation/{POLICY}/exp-0_20260826_025022_725")
OUTPUT = Path(f"runs/simulation/psnr_by_iteration_{POLICY}_source-{SOURCE_FILTER}.png")


def _load_psnr_by_iteration(path: Path) -> dict[str, list[tuple[float, float]]]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                records.append(json.loads(line))

    # The peer PSNR is reported by the receiving client.  Match each sample
    # to the source client's nearest recorded personalization iteration.
    iterations = defaultdict(list)
    for record in records:
        telemetry = dict(record.get("telemetry", record))
        value = dict(telemetry.get("personalization", {})).get("iteration")
        if value is not None:
            iterations[_client_key(record.get("client_id", ""))].append((
                float(record.get("timestamp_ms", 0.0) or 0.0),
                float(value or 0.0),
            ))

    values = defaultdict(list)
    for record in records:
        telemetry = dict(record.get("telemetry", record))
        timestamp = float(record.get("timestamp_ms", 0.0) or 0.0)
        for peer_id, raw_peer in dict(telemetry.get("peer", {})).items():
            peer = dict(raw_peer)
            if float(peer.get("psnr_sample_count", 0.0) or 0.0) <= 0.0:
                continue
            source_id = _client_key(peer_id)
            history = iterations.get(source_id, [])
            if not history:
                continue
            iteration = min(history, key=lambda item: abs(item[0] - timestamp))[1]
            values[source_id].append((
                iteration,
                float(peer.get("qc_psnr_avg", 0.0) or 0.0),
            ))
    return dict(values)


def main() -> None:
    import matplotlib.pyplot as plt

    simulation_path = _metrics_path(SIMULATION_METRICS, POLICY)
    emulation_path = _metrics_path(EMULATION_METRICS, POLICY)
    simulation = _load_psnr_by_iteration(simulation_path)
    emulation = _load_psnr_by_iteration(emulation_path)
    sources = sorted(set(simulation) | set(emulation))
    if SOURCE_FILTER is not None:
        sources = [source for source in sources if source == SOURCE_FILTER]
    if not sources:
        raise ValueError("no PSNR samples found for the selected source")

    figure, axes = plt.subplots(
        len(sources), 1, figsize=(10, max(3.5, 3.0 * len(sources))),
        squeeze=False, sharex=False,
    )
    for index, source_id in enumerate(sources):
        axis = axes[index][0]
        if source_id in simulation:
            x, y = zip(*_average_source_psnr(simulation[source_id]))
            axis.plot(x, y, linewidth=1.5, label="simulation")
        if source_id in emulation:
            x, y = zip(*_average_source_psnr(emulation[source_id]))
            axis.plot(x, y, linestyle="--", linewidth=1.5, label="emulation")
        axis.set_title(f"source client-{source_id}")
        axis.set_ylabel("PSNR (dB)")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    axes[-1][0].set_xlabel("Source personalization iteration")
    figure.suptitle(f"Peer PSNR by source personalization iteration ({POLICY})")
    figure.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=160)
    print(f"simulation metrics: {simulation_path}")
    print(f"emulation metrics: {emulation_path}")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
