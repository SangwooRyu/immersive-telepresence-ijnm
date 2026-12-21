"""Plot per-run dynamic bandwidth, receiving-client latency, and FPS over time."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import yaml

from emulation.analysis._plot_result import COLORS, POLICIES as ALL_POLICIES
from emulation.analysis.analyze_policy import compare_by_run
from emulation.analysis.metrics import number


POLICIES = ("drl-psnr-h", "peer-edge", "all-edge")
LABELS = ("DRL (PSNR-H)", "Peer-edge", "All-edge")
LINESTYLES = ("-", "--", ":")
BANDWIDTH_TRACES = {
    1: {"client-0": "car_6", "client-1": "train_5", "client-2": "tram_44"},
    2: {"client-0": "bus_7", "client-1": "tram_4", "client-2": "ferry_19"},
    3: {"client-0": "tram_39", "client-1": "ferry_2", "client-2": "train_20"},
    4: {"client-0": "tram_2", "client-1": "tram_32", "client-2": "tram_2"},
    5: {"client-0": "tram_55", "client-1": "train_18", "client-2": "tram_31"},
}
DEFAULT_ROOT = Path("runs/emulation/ijnm-rev/dynamic")
DEFAULT_OUTPUT = Path("runs/emulation/ijnm-rev/analysis/dynamic_time")
TRACE_ROOT = Path("models/bandwidth_traces/test")


def discover_runs(root: Path) -> dict[int, dict[str, Path]]:
    rows = [{"policy": policy, "run_id": path.parent.name}
            for policy in POLICIES for path in (root / policy).glob("*/metrics.jsonl")]
    runs: dict[int, dict[str, Path]] = {}
    for row in compare_by_run(rows, list(POLICIES)):
        runs.setdefault(row["run_number"], {})[row["policy"]] = (
            root / row["policy"] / row["run_id"] / "metrics.jsonl"
        )
    for policy in POLICIES:
        count = sum(policy in paths for paths in runs.values())
        if count != len(BANDWIDTH_TRACES):
            raise ValueError(f"{root / policy}: expected 5 runs for the trace mapping, found {count}")
    return runs


def load_series(path: Path) -> dict[str, dict[str, list[tuple[float, float]]]]:
    """Use current peer_quality windows; skip placement and avatar events.

    Each client's time zero is estimated from its first window's start.
    FPS includes zero-render windows and is not clipped. Latency is the
    unweighted mean of measured peer-window averages, as in the old plot.
    Missing latency is NaN so unmeasured windows leave visible gaps.
    """
    records: dict[str, list[tuple[float, float, dict]]] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if record.get("record_type") is not None:
                    continue
                telemetry = record.get("telemetry", record)
                client = str(record.get("client_id", telemetry.get("client_id", "")))
                if not client:
                    raise ValueError("missing client_id")
                timestamp = number(record.get("timestamp_ms", telemetry.get("timestamp_ms"))) / 1000
                duration = number(telemetry["window_sec"], nonnegative=True)
                if not duration:
                    raise ValueError("window_sec must be positive")
                peers = list(telemetry["peer_quality"].values())
                fps = [number(peer["rendering_fps"], nonnegative=True) for peer in peers]
                latency = [number(peer["e2e_avg_ms"], nonnegative=True) for peer in peers
                           if number(peer["e2e_count"], nonnegative=True) > 0]
                records.setdefault(client, []).append((timestamp, duration, {
                    "fps": mean(fps) if fps else 0.0,
                    "latency": mean(latency) if latency else math.nan,
                }))
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    result = {}
    for client in BANDWIDTH_TRACES[1]:
        windows = sorted(records.get(client, []), key=lambda row: row[0])
        if not windows:
            raise ValueError(f"{path}: no telemetry for {client}")
        start = windows[0][0] - windows[0][1]
        result[client] = {key: [(timestamp - start, values[key])
                                for timestamp, _, values in windows]
                          for key in ("latency", "fps")}
    return result


def trace_scale(metrics_path: Path) -> float:
    config_path = metrics_path.with_name("default.yaml")
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    network = config["network"]
    if not network.get("bandwidth_emulation_enabled", False):
        raise ValueError(f"{config_path}: bandwidth emulation is disabled")
    scale = number(network.get("trace_scale_factor", 1.0), nonnegative=True)
    if not scale:
        raise ValueError(f"{config_path}: trace_scale_factor must be positive")
    return scale


def load_bandwidth(path: Path, scale: float, duration: float) -> list[tuple[float, float]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                timestamp, value = line.replace(",", " ").split()[:2]
                rows.append((number(timestamp, nonnegative=True),
                             max(number(value, nonnegative=True) * scale, 0.01)))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    rows.sort()
    if not rows or rows[0][0] != 0 or rows[-1][0] <= 0:
        raise ValueError(f"{path}: trace must start at zero and have positive duration")
    # BandwidthEmulator replays elapsed % last_timestamp, so the final row
    # marks the wrap boundary rather than a rate held after the trace ends.
    period = rows[-1][0]
    visible = [(cycle * period + time, value)
               for cycle in range(math.floor(duration / period) + 1)
               for time, value in rows[:-1] if cycle * period + time <= duration]
    return [*visible, (duration, visible[-1][1])]


def plot(run_number: int, paths: dict[str, Path], output: Path,
         trace_root: Path = TRACE_ROOT, client_id: str | None = None) -> None:
    import matplotlib.pyplot as plt

    clients = [client_id] if client_id else list(BANDWIDTH_TRACES[run_number])
    series = {policy: load_series(path) for policy, path in paths.items()}
    scales = {policy: trace_scale(path) for policy, path in paths.items()}
    if len(set(scales.values())) != 1:
        raise ValueError(f"Run {run_number}: policies have different bandwidth scales: {scales}")
    scale = next(iter(scales.values()))
    duration = max(time for policy in series.values() for client in clients
                   for time, _ in policy[client]["fps"])
    bandwidth = {client: load_bandwidth(trace_root / BANDWIDTH_TRACES[run_number][client],
                                       scale, duration) for client in clients}
    with plt.rc_context({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 14}):
        figure, axes = plt.subplots(3, len(clients), figsize=(6 * len(clients), 9),
                                    sharex=True, sharey="row", squeeze=False)
        try:
            figure.suptitle(f"Dynamic Run {run_number}", fontsize=17)
            for column, client in enumerate(clients):
                axes[0, column].set_title(f"{client} / {BANDWIDTH_TRACES[run_number][client]}")
                axes[0, column].step(*zip(*bandwidth[client]), where="post",
                                     color="black", linewidth=1.6, label="Available BW")
                for policy, label, style in zip(POLICIES, LABELS, LINESTYLES):
                    for row, metric in ((1, "latency"), (2, "fps")):
                        axes[row, column].plot(
                            *zip(*series[policy][client][metric]),
                            color=COLORS[ALL_POLICIES.index(policy)], linestyle=style,
                            linewidth=1.5, label=label,
                        )
                axes[2, column].set_xlabel("Time (s)")
            for row, label in enumerate(("BW (Mbps)", "E2E Latency (ms)", "FPS")):
                axes[row, 0].set_ylabel(label)
            for axis in axes.flat:
                axis.set_xlim(0, duration)
                axis.set_ylim(bottom=0)
                axis.grid(True, alpha=0.3)
                axis.spines["top"].set_visible(False)
                axis.spines["right"].set_visible(False)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            policy_handles, policy_labels = axes[1, 0].get_legend_handles_labels()
            figure.legend(handles + policy_handles, labels + policy_labels,
                          loc="lower center", ncol=2 if len(clients) == 1 else 4, frameon=False)
            figure.tight_layout(rect=(0, 0.08, 1, 0.95))
            output.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(output, dpi=160)
        finally:
            plt.close(figure)
    print(f"Run {run_number} (bandwidth scale: {scale:g})")
    for policy in POLICIES:
        print(f"  {policy}: {paths[policy].parent.name}")
    print(f"wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--trace-root", type=Path, default=TRACE_ROOT)
    parser.add_argument("--run", "--setting", type=int, choices=tuple(BANDWIDTH_TRACES),
                        help="plot only this run (default: all five)")
    parser.add_argument("--client-id", choices=tuple(BANDWIDTH_TRACES[1]),
                        help="plot only this client (default: all three columns)")
    args = parser.parse_args()
    try:
        runs = discover_runs(args.input)
        for run_number in ([args.run] if args.run else BANDWIDTH_TRACES):
            suffix = f"_{args.client_id}" if args.client_id else ""
            plot(run_number, runs[run_number],
                 args.output_dir / f"dynamic_time_run{run_number}{suffix}.png",
                 args.trace_root, args.client_id)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
