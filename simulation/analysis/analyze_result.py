"""Analyze saved simulation latency measurements without rerunning the simulator.

Usage (from the repository root)::

    conda run -n vv-sim python -m simulation.analysis.analyze_result

Each run mean is sample weighted; policy mean/std are across run means.
Stage means describe different task populations and cannot be added to E2E.
Local peer timing is averaged over task starts by the simulator, but only the
processed count is saved: that count is used as an approximate weight here.
Local self timing is not saved, and transfer times are hard-coded placeholders.
Neither is treated as a measured zero.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev


DEFAULT_ROOT = Path("runs/simulation/fidelity_metrics")
POLICY_ORDER = ("all-local", "self-edge", "peer-edge", "pers-edge", "all-edge", "mixed-1", "mixed-2", "mixed-3", "mixed-4")

@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    weight_basis: str


METRICS = (
    Metric("e2e", "Peer E2E", "latency_sample_count"),
    Metric("client_peer_queue", "Client peer queue", "processed frames (approximate)"),
    Metric("client_peer_compute", "Client peer compute", "processed frames (approximate)"),
    *(
        Metric(f"edge_{lane}_{part}", f"Edge {lane} {part}", "tasks started")
        for lane in ("self", "peer", "personalization")
        for part in ("queue", "compute")
    ),
    Metric("client_self_queue", "Client self queue", "not recorded"),
    Metric("client_self_compute", "Client self compute", "not recorded"),
    Metric("uplink", "Client to edge transfer", "placeholder; not measured"),
    Metric("downlink", "Edge to client transfer", "placeholder; not measured"),
)

COUNT_LABELS = {
    "self_generated": "Self generated frames",
    "self_completed": "Self completed frames",
    "self_dropped": "Self dropped frames",
    "peer_received": "Peer received frames",
    "peer_rendered": "Peer rendered frames",
    "client_peer_dropped": "Client peer queue drops",
    "edge_self_dropped": "Edge self task drops",
    "edge_peer_dropped": "Edge peer task drops",
    "edge_personalization_dropped": "Edge personalization task drops",
    "edge_delivery_dropped": "Edge peer delivery drops",
}


@dataclass
class WeightedMean:
    total: float = 0.0
    count: float = 0.0

    def add(self, value: object, count: object) -> None:
        if value is None or count is None:
            return
        value, count = float(value), float(count)
        if not math.isfinite(value) or not math.isfinite(count) or count < 0:
            raise ValueError("latency values/counts must be finite and counts non-negative")
        if count > 0:
            self.total += value * count
            self.count += count

    @property
    def value(self) -> float:
        return self.total / self.count if self.count else math.nan


def read_run(path: Path) -> dict[str, WeightedMean]:
    """Stream one run, deduplicating global edge statistics per timestamp."""
    result = {metric.key: WeightedMean() for metric in METRICS}
    edge_windows = set()
    records = 0
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                telemetry = record.get("telemetry", record)
                records += 1
                for peer in telemetry.get("peer", {}).values():
                    result["e2e"].add(
                        peer.get("e2e_avg_ms"), peer.get("latency_sample_count")
                    )
                fidelity = telemetry.get("fidelity", {})
                for part in ("queue", "compute"):
                    result[f"client_peer_{part}"].add(
                        fidelity.get(f"peer_stage_{part}_ms"),
                        fidelity.get("peer_stage_processed_frames"),
                    )
                # edge_timing is global and copied into each client's record.
                # fidelity.self_stage_* is also copied from edge self timing;
                # it is not a measurement of the client's local self stage.
                edge = telemetry.get("edge_timing", {})
                if edge:
                    timestamp = record.get("timestamp_ms", telemetry.get("timestamp_ms"))
                    if timestamp is None:
                        raise ValueError("edge timing requires timestamp_ms for deduplication")
                    if timestamp not in edge_windows:
                        edge_windows.add(timestamp)
                        for lane, timing in edge.get("by_lane", {}).items():
                            for part in ("queue", "compute"):
                                key = f"edge_{lane}_{part}"
                                if key in result:
                                    result[key].add(
                                        timing.get(f"{part}_ms_mean"), timing.get("started")
                                    )
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not records:
        raise ValueError(f"no telemetry records in {path}")
    return result


def analyze(root: Path, policies: list[str]) -> tuple[list[dict], list[dict]]:
    """Return policy summaries and individual run measurements in long format."""
    summaries, run_rows = [], []
    for policy in policies:
        paths = sorted((root / policy).glob("*/metrics.jsonl"))
        if not paths:
            raise ValueError(f"no metrics.jsonl runs found for policy {policy!r} below {root}")
        runs = [read_run(path) for path in paths]
        for metric in METRICS:
            values = []
            total_weight = 0.0
            for path, run in zip(paths, runs):
                measurement = run[metric.key]
                if math.isfinite(measurement.value):
                    values.append(measurement.value)
                total_weight += measurement.count
                run_rows.append({
                    "policy": policy, "run": path.parent.name,
                    "metric": metric.key, "mean_ms": measurement.value,
                    "weight": measurement.count, "weight_basis": metric.weight_basis,
                })
            summaries.append({
                "policy": policy, "metric": metric.key,
                "mean_ms": mean(values) if values else math.nan,
                "std_ms": stdev(values) if len(values) > 1 else (0.0 if values else math.nan),
                "runs": len(runs), "measured_runs": len(values),
                "weight": total_weight, "weight_basis": metric.weight_basis,
            })
    return summaries, run_rows


def read_frame_counts(path: Path) -> dict[str, float]:
    """Sum client window counters; take the last global cumulative edge counters.

    Rendered frames count receiving client/peer events, not unique source frames.
    Edge task drops include uplink/worker queue replacements. Delivery drops
    are a separate outbox counter, so these must not form one frame-drop total.
    Counts cover recorded telemetry windows; any unlogged final partial window
    is excluded from client counters.
    """
    counts = {key: [] for key in COUNT_LABELS}
    latest_timestamp = -math.inf
    latest_edge = {}

    def add(key: str, value: object) -> None:
        if value is not None:
            value = float(value)
            if not math.isfinite(value) or value < 0:
                raise ValueError("frame counts must be finite and non-negative")
            counts[key].append(value)

    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                telemetry = record.get("telemetry", record)
                self_counts = telemetry.get("self", {})
                for name in ("generated", "completed", "dropped"):
                    add(f"self_{name}", self_counts.get(name))
                for peer in telemetry.get("peer", {}).values():
                    add("peer_rendered", peer.get("rendering_sample_count"))
                fidelity = telemetry.get("fidelity", {})
                add("peer_received", fidelity.get("peer_input_received_frames"))
                add("client_peer_dropped", fidelity.get("peer_input_dropped_frames"))
                edge = telemetry.get("drops", {}).get("edge", {})
                if edge:
                    timestamp = record.get("timestamp_ms", telemetry.get("timestamp_ms"))
                    if timestamp is None:
                        raise ValueError("edge drop counters require timestamp_ms")
                    timestamp = float(timestamp)
                    if timestamp > latest_timestamp:
                        latest_timestamp, latest_edge = timestamp, edge
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    for lane in ("self", "peer", "personalization"):
        add(f"edge_{lane}_dropped", latest_edge.get(f"coalesced_task_{lane}"))
    add("edge_delivery_dropped", latest_edge.get("coalesced_delivery_peer"))
    return {key: sum(values) if values else math.nan for key, values in counts.items()}


def analyze_frame_counts(root: Path, policies: list[str]) -> tuple[list[dict], list[dict]]:
    summaries, run_rows = [], []
    for policy in policies:
        paths = sorted((root / policy).glob("*/metrics.jsonl"))
        if not paths:
            raise ValueError(f"no metrics.jsonl runs found for policy {policy!r} below {root}")
        runs = [read_frame_counts(path) for path in paths]
        for key in COUNT_LABELS:
            values = [run[key] for run in runs if math.isfinite(run[key])]
            summaries.append({
                "policy": policy, "metric": key,
                "mean_count": mean(values) if values else math.nan,
                "std_count": stdev(values) if len(values) > 1 else (0.0 if values else math.nan),
                "total_count": sum(values) if values else math.nan,
                "runs": len(runs), "measured_runs": len(values),
            })
        run_rows.extend({"policy": policy, "run": path.parent.name, **run}
                        for path, run in zip(paths, runs))
    return summaries, run_rows


def print_frame_counts(rows: list[dict], policies: list[str]) -> None:
    lookup = {(row["policy"], row["metric"]): row for row in rows}
    table = [["Count per run (mean +/- std)", *policies]]
    for key, label in COUNT_LABELS.items():
        cells = [label]
        for policy in policies:
            row = lookup[policy, key]
            cell = f"{row['mean_count']:.2f} +/- {row['std_count']:.2f}" if row["measured_runs"] else "N/A"
            if 0 < row["measured_runs"] < row["runs"]:
                cell += f" ({row['measured_runs']}/{row['runs']} runs)"
            cells.append(cell)
        table.append(cells)
    widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    print()
    for row in table:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)))
    print("\nClient counts sum recorded windows across all clients and peer directions.")
    print("Rendered counts are receiving-client events, not unique source frames.")
    print("Edge drops use the last cumulative snapshot once per run, not a sum of windows.")
    print("Task, local queue, and delivery drops are separate events; do not sum them as unique dropped frames.")


def print_table(rows: list[dict], policies: list[str]) -> None:
    lookup = {(row["policy"], row["metric"]): row for row in rows}
    table = [["Latency (ms; mean +/- run std)", *policies]]
    for metric in METRICS:
        cells = [metric.label]
        for policy in policies:
            row = lookup[policy, metric.key]
            if row["measured_runs"]:
                cell = f"{row['mean_ms']:.2f} +/- {row['std_ms']:.2f}"
                if row["measured_runs"] != row["runs"]:
                    cell += f" ({row['measured_runs']}/{row['runs']} runs)"
            else:
                cell = "N/A"
            cells.append(cell)
        table.append(cells)
    widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    for row in table:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)))
    print("\nE2E: weighted by latency samples. Edge: weighted by starts, deduplicated per window.")
    print("Client peer: weighted by processed frames (approximation; start counts are not saved).")
    print("N/A: no measured samples, inactive stage, or timing not recorded.")
    print("Local self timings are not recorded; transfer fields are zero placeholders.")
    print("Stage means use different task populations; their sum is not an E2E breakdown.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--policies", nargs="+", metavar="POLICY", help="default: all policies found under metrics root")
    args = parser.parse_args()
    discovered = {path.parent.parent.name for path in args.metrics_root.glob("*/*/metrics.jsonl")}
    policies = args.policies or [p for p in POLICY_ORDER if p in discovered] + sorted(discovered - set(POLICY_ORDER))
    if not policies:
        parser.error(f"no policy runs found below {args.metrics_root}")
    try:
        rows, _ = analyze(args.metrics_root, policies)
        count_rows, _ = analyze_frame_counts(args.metrics_root, policies)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print_table(rows, policies)
    print_frame_counts(count_rows, policies)


if __name__ == "__main__":
    main()
