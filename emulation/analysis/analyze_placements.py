"""Summarize overall pipeline placement shares, weighted by residence time."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from emulation.analysis.analyze_runs import print_table, write_csv
from emulation.analysis.metrics import number
from emulation.common.placement import Placement


DEFAULT_INPUT = Path("runs/emulation/ijnm-rev/dynamic/drl-psnr-h")
PIPELINES = (
    ("self_pipeline", "task_names", "edge_task_names"),
    ("peer_rendering", "rendering_peer_ids", "edge_rendering_peer_ids"),
    ("personalization", "task_names", "edge_task_names"),
)


def summarize_pipelines(placements: list[dict]) -> list[dict]:
    """Pool client-seconds across runs, grouping by the number of local tasks.

    Peer rendering counts source peers as tasks. Keep different task counts
    separate if the input contains clients with different pipeline sizes.
    Include unobserved local-count categories with zero duration.
    """
    durations = defaultdict(float)
    totals = defaultdict(float)
    for row in placements:
        placement = json.loads(row["placement"])
        for pipeline, tasks_key, edge_key in PIPELINES:
            fields = placement[pipeline]
            task_count = len(fields[tasks_key])
            local_count = task_count - len(fields[edge_key])
            totals[pipeline, task_count] += row["duration_sec"]
            durations[pipeline, task_count, local_count] += row["duration_sec"]
    rows = []
    for pipeline, _, _ in PIPELINES:
        for _, task_count in sorted(key for key in totals if key[0] == pipeline):
            total = totals[pipeline, task_count]
            for local_count in range(task_count, -1, -1):
                duration = durations[pipeline, task_count, local_count]
                label = ("all local" if local_count == task_count else
                         "all edge" if local_count == 0 else f"{local_count} local")
                rows.append({
                    "pipeline": pipeline,
                    "placement": label,
                    "task_count": task_count,
                    "local_count": local_count,
                    "edge_count": task_count - local_count,
                    "duration_sec": duration,
                    "total_duration_sec": total,
                    "duration_ratio": duration / total if total else 0.0,
                    "duration_percent": 100 * duration / total if total else 0.0,
                })
    return rows


def placement_key(raw: dict) -> str:
    """Ignore list ordering and metadata when comparing execution locations."""
    placement = Placement.from_dict(raw).to_dict()
    canonical = {
        pipeline: {name: sorted(values) for name, values in fields.items()}
        for pipeline, fields in placement.items()
    }
    return json.dumps(canonical, sort_keys=True, separators=(",", ":"))


def analyze(path: Path) -> tuple[dict, list[dict], list[dict]]:
    """Use published placements, from first decision to last client observation.

    A decision's timestamp approximates application time; logs do not contain
    client application acknowledgements. The last observation is the later of
    the client's last decision and telemetry timestamp. Avatar events do not
    extend residence time. The first decision is compared with its recorded
    previous placement; later decisions are compared with the preceding one.
    """
    decisions = defaultdict(list)
    ends = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                kind = record.get("record_type")
                if kind is not None and kind != "placement_decision":
                    continue
                telemetry = record.get("telemetry", record)
                if kind is None and "peer_quality" not in telemetry:
                    raise ValueError("expected peer_quality telemetry")
                client = record.get("client_id", telemetry.get("client_id"))
                if not isinstance(client, str) or not client:
                    raise ValueError("missing client_id")
                timestamp = number(record.get("timestamp_ms", telemetry.get("timestamp_ms")))
                ends[client] = max(ends.get(client, timestamp), timestamp)
                if kind == "placement_decision":
                    decision = record["decision"]
                    selected = placement_key(decision["placement"])
                    previous = placement_key(decision["previous_placement"])
                    decisions[client].append((timestamp, selected, previous))
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not decisions:
        raise ValueError(f"no placement_decision records in {path}")
    missing = set(ends) - set(decisions)
    if missing:
        raise ValueError(f"{path}: clients without placement decisions: {sorted(missing)}")

    clients, placements = [], []
    for client, events in sorted(decisions.items()):
        events.sort(key=lambda event: event[0])
        start, end = events[0][0], ends[client]
        total_sec = (end - start) / 1000
        if total_sec <= 0:
            raise ValueError(f"{path}: nonpositive observation duration for {client}")
        durations = defaultdict(float)
        changes = 0
        previous = events[0][2]
        for index, (timestamp, selected, _) in enumerate(events):
            changes += selected != previous
            following = events[index + 1][0] if index + 1 < len(events) else end
            durations[selected] += (following - timestamp) / 1000
            previous = selected
        identity = {"run_id": path.parent.name, "client_id": client}
        clients.append({
            **identity,
            "decision_count": len(events),
            "placement_change_count": changes,
            "unique_placement_count": len(durations),
            "start_timestamp_ms": start,
            "end_timestamp_ms": end,
            "total_duration_sec": total_sec,
        })
        for selected, duration in sorted(durations.items()):
            placements.append({
                **identity,
                "placement": selected,
                "duration_sec": duration,
                "total_duration_sec": total_sec,
                "duration_ratio": duration / total_sec,
                "duration_percent": 100 * duration / total_sec,
            })

    summary = {
        "run_id": path.parent.name,
        "client_count": len(clients),
        "decision_count": sum(row["decision_count"] for row in clients),
        "placement_change_count": sum(row["placement_change_count"] for row in clients),
        "total_client_duration_sec": sum(row["total_duration_sec"] for row in clients),
    }
    return summary, clients, placements


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "--metrics-root", type=Path, default=DEFAULT_INPUT,
                        help="directory containing <run>/metrics.jsonl")
    parser.add_argument("--output", type=Path, help="output directory (default: <input>/analysis)")
    args = parser.parse_args()
    paths = sorted(args.input.glob("*/metrics.jsonl"))
    if not paths:
        parser.error(f"no <run>/metrics.jsonl files below {args.input}")
    summaries, clients, placements = [], [], []
    try:
        for path in paths:
            summary, client_rows, placement_rows = analyze(path)
            summaries.append(summary)
            clients.extend(client_rows)
            placements.extend(placement_rows)
        output = args.output or args.input / "analysis"
        write_csv(output / "placement_run_summary.csv", summaries)
        write_csv(output / "placement_client_summary.csv", clients)
        write_csv(output / "placement_durations.csv", placements)
        pipeline_rows = summarize_pipelines(placements)
        write_csv(output / "placement_pipeline_summary.csv", pipeline_rows)
        total_changes = sum(row["placement_change_count"] for row in summaries)
        total_decisions = sum(row["decision_count"] for row in summaries)
        write_csv(output / "placement_overall_summary.csv", [{
            "run_count": len(summaries),
            "run_client_count": len(clients),
            "decision_count": total_decisions,
            "placement_change_count": total_changes,
            "mean_changes_per_run": total_changes / len(summaries),
            "mean_changes_per_run_client": total_changes / len(clients),
        }])
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Overall: {len(summaries)} runs, {len(clients)} run/client pairs; "
          f"{total_decisions} decisions, {total_changes} changes "
          f"(mean {total_changes / len(summaries):.2f}/run, "
          f"{total_changes / len(clients):.2f}/run/client)")
    print_table(["pipeline", "placement", "local/total", "duration(s)", "share(%)"], [
        [row["pipeline"], row["placement"], f'{row["local_count"]}/{row["task_count"]}',
         f'{row["duration_sec"]:.3f}', f'{row["duration_percent"]:.2f}']
        for row in pipeline_rows
    ])
    print(f"wrote placement CSV summaries to {output}")


if __name__ == "__main__":
    main()
