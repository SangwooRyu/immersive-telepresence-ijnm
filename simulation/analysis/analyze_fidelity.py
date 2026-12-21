"""Compare simulator fidelity metrics for fixed placement policies."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from common.config import (
    DEFAULT_RUNTIME_CONFIG_PATH,
    load_personalization_config,
    load_yaml_config,
)
from common.mixed_policy import resolve_fixed_placements
from simulation.env import TelepresenceSimEnv
from simulation.profile_manager import ProfileManager
from simulation.evaluation import force_placement, run_fixed_placement_episode
from simulation.bandwidth_trace import configure_stable_bandwidth as _configure_stable_bandwidth


DEFAULT_POLICIES = ("all-local", "self-edge", "peer-edge", "pers-edge", "all-edge", "mixed-1", "mixed-2", "mixed-3", "mixed-4")


def load_simulation_config(path: Path) -> dict[str, object]:
    """Load the shared runtime config used by the current simulator."""
    config = load_yaml_config(path)
    config["personalization"] = load_personalization_config()
    return config


cfg = load_simulation_config(DEFAULT_RUNTIME_CONFIG_PATH)


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    return mean(values), stdev(values) if len(values) > 1 else 0.0


def _edge_timing_mean(records: list[dict[str, object]], key: str) -> float:
    """Average global edge timing once per telemetry window."""
    windows = {}
    for record in records:
        timestamp = record.get("timestamp_ms", 0)
        telemetry = dict(record.get("telemetry", record))
        timing = dict(telemetry.get("edge_timing", {}))
        if timing:
            windows[timestamp] = timing
    weighted = sum(
        float(timing.get(key, 0.0)) * int(timing.get("tasks_started", 0))
        for timing in windows.values()
    )
    samples = sum(
        int(timing.get("tasks_started", 0)) for timing in windows.values()
    )
    return weighted / samples if samples else 0.0


def _workload_rates(records: list[dict[str, object]]) -> dict[str, float]:
    """Aggregate global edge workload counters into per-second rates."""
    windows = {}
    for record in records:
        timestamp = record.get("timestamp_ms", 0)
        telemetry = dict(record.get("telemetry", record))
        workload = dict(telemetry.get("workload", {}))
        if workload:
            windows[timestamp] = workload
    # Each telemetry window is repeated once per client. Use unique timestamps
    # for the global edge counters, while deriving duration from one record per
    # window.
    unique_records = {}
    for record in records:
        unique_records[record.get("timestamp_ms", 0)] = record
    duration_sec = sum(
        float(dict(record.get("telemetry", record)).get("window_sec", 0.0))
        for record in unique_records.values()
    )
    duration_sec = max(duration_sec, 1e-6)
    result = {}
    for lane in ("self", "peer", "personalization"):
        totals = {key: 0 for key in ("submitted", "started", "completed", "coalesced")}
        for workload in windows.values():
            for key in totals:
                totals[key] += int(
                    dict(workload.get("by_lane", {})).get(lane, {}).get(key, 0)
                )
        for key, value in totals.items():
            result[f"{lane}_{key}_rate"] = value / duration_sec
    return result


def _client_workload_rates(records: list[dict[str, object]]) -> dict[str, float]:
    """Aggregate client generation, completion, drop, and render rates."""
    windows = {}
    totals = {
        "self_generated": 0.0,
        "self_completed": 0.0,
        "self_dropped": 0.0,
        "peer_rendered": 0.0,
    }
    for record in records:
        timestamp = record.get("timestamp_ms", 0)
        telemetry = dict(record.get("telemetry", record))
        windows.setdefault(timestamp, telemetry.get("window_sec", 0.0))
        self_metrics = dict(telemetry.get("self", {}))
        totals["self_generated"] += float(self_metrics.get("generated", 0.0))
        totals["self_completed"] += float(self_metrics.get("completed", 0.0))
        totals["self_dropped"] += float(self_metrics.get("dropped", 0.0))
        for peer in dict(telemetry.get("peer", {})).values():
            totals["peer_rendered"] += float(
                dict(peer).get("rendering_sample_count", 0.0)
            )
    duration_sec = max(sum(float(value) for value in windows.values()), 1e-6)
    return {
        f"client_{key}_rate": value / duration_sec
        for key, value in totals.items()
    }


def _psnr_mean(
    records: list[dict[str, object]],
    tail_window_sec: float | None = None,
) -> float:
    """Compute the sample-count-weighted peer PSNR mean."""
    total = samples = 0.0
    end_timestamp_ms = max(
        (float(record.get("timestamp_ms", 0.0) or 0.0) for record in records),
        default=0.0,
    )
    tail_start_ms = (
        end_timestamp_ms - float(tail_window_sec) * 1000.0
        if tail_window_sec is not None
        else None
    )
    for record in records:
        if tail_start_ms is not None and float(
            record.get("timestamp_ms", 0.0) or 0.0
        ) < tail_start_ms:
            continue
        telemetry = dict(record.get("telemetry", record))
        for raw_peer in dict(telemetry.get("peer", {})).values():
            peer = dict(raw_peer)
            count = float(peer.get("psnr_sample_count", 0.0) or 0.0)
            total += float(peer.get("qc_psnr_avg", 0.0) or 0.0) * count
            samples += count
    return total / samples if samples else 0.0


def configure_stable_bandwidth() -> None:
    """Disable traces and make every simulated client link 1000 Mbps."""
    _configure_stable_bandwidth(cfg)


def configure_debug_contention(enabled: bool) -> None:
    """Enable temporary per-task contention diagnostics."""
    cfg["simulation"]["debug_contention"] = bool(enabled)


def configure_fixed_avatar_mapping() -> None:
    """Match simulation QoE curves to emulation avatar order.

    The simulator has no separate avatar_id field; QoE curves are the
    avatar-quality model used for PSNR.  Curves are loaded in sorted order,
    so ordered mapping assigns id1, id3, and id4 to clients 0, 1, and 2.
    This is independent of the randomly selected hardware node_id.
    """
    cfg["simulation"]["qoe"]["client_mapping"] = "ordered"


def run_once(
    policy: str,
    seed: int,
    intervals: int | None,
    metrics_path: Path | None = None,
    node_ids: tuple[int, ...] | None = None,
    *, fr: bool = False,
) -> dict[str, object]:
    evaluate_episode = run_fixed_placement_episode
    if fr:
        from simulation.evaluation_fr import run_fixed_placement_episode as evaluate_episode
    env = TelepresenceSimEnv(
        cfg,
        ProfileManager(
            cfg["simulation"]["profile"]["root"],
            cfg["simulation"]["max_num_clients"],
        ),
    )
    reset_options = {"num_clients": 3}
    if node_ids is not None:
        reset_options["node_ids"] = node_ids
    env.reset(seed=seed, options=reset_options)
    fixed_placements = resolve_fixed_placements(policy, range(len(env.clients)))
    for client in env.clients:
        force_placement(client, fixed_placements.get(str(client.client_id), policy))
    result = evaluate_episode(env, policy, intervals=intervals)
    if metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with metrics_path.open("w", encoding="utf-8") as stream:
            for record in result["telemetry_records"]:
                stream.write(json.dumps(record) + "\n")
    return {
        "policy": policy,
        "fr": fr,
        "seed": seed,
        "fps": float(result["mean_rendering_fps"]),
        "e2e_ms": float(result["mean_e2e_latency_ms"]),
        "psnr": _psnr_mean(list(result["telemetry_records"])),
        "psnr_last_20s": _psnr_mean(
            list(result["telemetry_records"]), tail_window_sec=20.0
        ),
        "fps_samples": int(result["rendering_sample_count"]),
        "e2e_samples": int(result["latency_sample_count"]),
        "edge_queue_ms_mean": _edge_timing_mean(
            list(result["telemetry_records"]), "queue_ms_mean"
        ),
        "edge_compute_ms_mean": _edge_timing_mean(
            list(result["telemetry_records"]), "compute_ms_mean"
        ),
        **_workload_rates(list(result["telemetry_records"])),
        **_client_workload_rates(list(result["telemetry_records"])),
    }


def analyze(
    policies: tuple[str, ...],
    repeats: int,
    intervals: int | None,
    metrics_root: Path | None = None,
    node_ids: tuple[int, ...] | None = None,
    *, fr: bool = False,
) -> list[dict[str, object]]:
    rows = []
    for policy in policies:
        runs = [
            run_once(
                policy,
                int(cfg["seed"]) + repeat,
                intervals,
                metrics_path=(
                    metrics_root / policy / f"repeat-{repeat + 1}" / "metrics.jsonl"
                    if metrics_root is not None else None
                ),
                node_ids=node_ids,
                fr=fr,
            )
            for repeat in range(repeats)
        ]
        fps_mean, fps_std = _mean_std([float(run["fps"]) for run in runs])
        e2e_mean, e2e_std = _mean_std([float(run["e2e_ms"]) for run in runs])
        psnr_mean, psnr_std = _mean_std([float(run["psnr"]) for run in runs])
        psnr_last_20s_mean, psnr_last_20s_std = _mean_std(
            [float(run["psnr_last_20s"]) for run in runs]
        )
        rows.append({
            "policy": policy,
            "fr": fr,
            "runs": len(runs),
            "fps_mean": fps_mean,
            "fps_std": fps_std,
            "e2e_mean_ms": e2e_mean,
            "e2e_std_ms": e2e_std,
            "psnr_mean": psnr_mean,
            "psnr_std": psnr_std,
            "psnr_last_20s_mean": psnr_last_20s_mean,
            "psnr_last_20s_std": psnr_last_20s_std,
            "fps_samples": sum(int(run["fps_samples"]) for run in runs),
            "e2e_samples": sum(int(run["e2e_samples"]) for run in runs),
            "edge_queue_ms_mean": mean(
                float(run["edge_queue_ms_mean"]) for run in runs
            ),
            "edge_compute_ms_mean": mean(
                float(run["edge_compute_ms_mean"]) for run in runs
            ),
            **{
                key: mean(float(run[key]) for run in runs)
                for key in runs[0]
                if key.endswith("_rate")
            },
        })
    return rows


def _format(value: object, digits: int = 2) -> str:
    if isinstance(value, float) and math.isnan(value):
        return "N/A"
    return f"{float(value):.{digits}f}"


def _print_table(rows: list[dict[str, object]]) -> None:
    headers = (
        "policy", "runs", "FPS mean±std", "E2E mean±std (ms)",
        "PSNR mean±std (dB)",
        "PSNR last 20s mean±std (dB)",
    )
    values = [
        (
            str(row["policy"]),
            str(row["runs"]),
            f"{_format(row['fps_mean'])}±{_format(row['fps_std'])}",
            f"{_format(row['e2e_mean_ms'])}±{_format(row['e2e_std_ms'])}",
            f"{_format(row['psnr_mean'])}±{_format(row['psnr_std'])}",
            f"{_format(row['psnr_last_20s_mean'])}±{_format(row['psnr_last_20s_std'])}",
        )
        for row in rows
    ]
    widths = [max(len(headers[index]), *(len(row[index]) for row in values)) for index in range(len(headers))]
    print("  ".join(headers[index].ljust(widths[index]) for index in range(len(headers))))
    print("  ".join("-" * width for width in widths))
    for row in values:
        print("  ".join(row[index].ljust(widths[index]) for index in range(len(headers))))


def _print_workload_table(rows: list[dict[str, object]]) -> None:
    print("\nEdge workload rate (events/sec)")
    headers = (
        "policy", "lane", "submitted", "started", "completed", "coalesced",
    )
    values = []
    for row in rows:
        for lane in ("self", "peer", "personalization"):
            values.append((
                str(row["policy"]), lane,
                _format(row[f"{lane}_submitted_rate"]),
                _format(row[f"{lane}_started_rate"]),
                _format(row[f"{lane}_completed_rate"]),
                _format(row[f"{lane}_coalesced_rate"]),
            ))
    widths = [max(len(headers[index]), *(len(row[index]) for row in values)) for index in range(len(headers))]
    print("  ".join(headers[index].ljust(widths[index]) for index in range(len(headers))))
    print("  ".join("-" * width for width in widths))
    for row in values:
        print("  ".join(row[index].ljust(widths[index]) for index in range(len(headers))))


def _print_client_workload_table(rows: list[dict[str, object]]) -> None:
    print("\nClient workload rate (events/sec)")
    headers = ("policy", "self generated", "self completed", "self dropped", "peer rendered")
    values = [
        (
            str(row["policy"]),
            _format(row["client_self_generated_rate"]),
            _format(row["client_self_completed_rate"]),
            _format(row["client_self_dropped_rate"]),
            _format(row["client_peer_rendered_rate"]),
        )
        for row in rows
    ]
    widths = [max(len(headers[index]), *(len(row[index]) for row in values)) for index in range(len(headers))]
    print("  ".join(headers[index].ljust(widths[index]) for index in range(len(headers))))
    print("  ".join("-" * width for width in widths))
    for row in values:
        print("  ".join(row[index].ljust(widths[index]) for index in range(len(headers))))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["policy"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare fixed-policy simulator FPS and E2E")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--intervals", type=int, default=None)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_RUNTIME_CONFIG_PATH,
        help="shared YAML runtime config (default: config/default.yaml)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="summary CSV path (default: --metrics-root/summary.csv)",
    )
    parser.add_argument("--metrics-root", type=Path, default=Path("runs/simulation/fidelity_metrics"))
    parser.add_argument(
        "--edge-process-overhead-ms",
        type=float,
        default=None,
        help="override the per-edge-GPU-task service overhead for this experiment",
    )
    parser.add_argument(
        "--client-process-overhead-ms",
        type=float,
        default=None,
        help="override the per-client-GPU-task service overhead for this experiment",
    )
    parser.add_argument(
        "--debug-contention",
        action="store_true",
        help="print temporary per-task active/pending GPU contention diagnostics",
    )
    for lane in ("self", "peer", "personalization"):
        parser.add_argument(
            f"--edge-{lane}-process-overhead-ms",
            type=float,
            default=None,
            help=f"override the edge {lane} service overhead for this experiment",
        )
    parser.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES, metavar="POLICY")
    parser.add_argument("--fr", action="store_true",
                        help="finalize rewards at the next accepted request using evaluation_fr")
    args = parser.parse_args()
    global cfg
    cfg = load_simulation_config(args.config)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.edge_process_overhead_ms is not None:
        if args.edge_process_overhead_ms < 0.0:
            parser.error("--edge-process-overhead-ms must be non-negative")
        cfg["simulation"]["edge_process_overhead_ms"] = args.edge_process_overhead_ms
    if args.client_process_overhead_ms is not None:
        if args.client_process_overhead_ms < 0.0:
            parser.error("--client-process-overhead-ms must be non-negative")
        cfg["simulation"]["client_process_overhead_ms"] = args.client_process_overhead_ms
    for lane in ("self", "peer", "personalization"):
        value = getattr(args, f"edge_{lane}_process_overhead_ms")
        if value is not None:
            if value < 0.0:
                parser.error(f"--edge-{lane}-process-overhead-ms must be non-negative")
            cfg["simulation"][f"edge_{lane}_process_overhead_ms"] = value
    configure_debug_contention(args.debug_contention)
    configure_fixed_avatar_mapping()
    configure_stable_bandwidth()
    output_path = args.output or args.metrics_root / "summary.csv"
    rows = analyze(
        tuple(args.policies),
        args.repeats,
        args.intervals,
        args.metrics_root,
        fr=args.fr,
    )
    _print_table(rows)
    # _print_workload_table(rows)
    # _print_client_workload_table(rows)
    _write_csv(output_path, rows)
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
