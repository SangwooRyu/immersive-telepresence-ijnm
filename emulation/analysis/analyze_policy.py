"""Summarize current emulation telemetry by policy, across repeated runs."""

from __future__ import annotations

import argparse
import math
import re
from itertools import groupby
from pathlib import Path
from statistics import mean, stdev

from emulation.analysis.analyze_runs import collect_runs, format_value, print_table, write_csv
from emulation.analysis.metrics import METRICS, discover_policies


def summarize(run_rows: list[dict], policies: list[str]) -> list[dict]:
    rows = []
    for policy in policies:
        runs = [row for row in run_rows if row["policy"] == policy]
        result = {"policy": policy, "runs": len(runs)}
        for key, _, _ in METRICS:
            values = [row[key] for row in runs if math.isfinite(row[key])]
            result[f"{key}_mean"] = mean(values) if values else math.nan
            result[f"{key}_std"] = stdev(values) if len(values) > 1 else (0.0 if values else math.nan)
            result[f"{key}_measured_runs"] = len(values)
        rows.append(result)
    return rows


def analyze_policy(policy_dir: Path) -> dict:
    """Return one policy's run-mean/sample-standard-deviation summary."""
    runs, _, _ = collect_runs(policy_dir.parent, [policy_dir.name])
    return summarize(runs, [policy_dir.name])[0]


def compare_by_run(run_rows: list[dict], policies: list[str]) -> list[dict]:
    """Align each policy's runs by chronological rank in its run-name timestamp.

    Names without the standard timestamp suffix fall back to run-ID order.
    Policies with fewer runs simply have no row for the missing ranks.
    """
    def run_order(row: dict) -> tuple[str, str]:
        run_id = row["run_id"]
        timestamp = re.search(r"(\d{8}_\d{6}_\d{3})$", run_id)
        return (timestamp.group(1) if timestamp else run_id, run_id)

    ranked = []
    for policy in policies:
        runs = sorted((row for row in run_rows if row["policy"] == policy), key=run_order)
        ranked.append([
            {"run_number": number, **row}
            for number, row in enumerate(runs, start=1)
        ])
    return [
        runs[index]
        for index in range(max((len(runs) for runs in ranked), default=0))
        for runs in ranked if index < len(runs)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "--metrics-root", dest="root", type=Path, default=Path("runs/emulation"))
    parser.add_argument("--output", type=Path, help="summary CSV (default: <input>/analysis/policy_summary.csv, or policy_run_summary.csv with --by-run)")
    parser.add_argument("--policies", nargs="+")
    parser.add_argument("--by-run", action="store_true",
                        help="compare policies by run number, oldest run-name timestamp first within each policy")
    args = parser.parse_args()
    policies = args.policies or discover_policies(args.root)
    if not policies:
        parser.error(f"no policy runs found below {args.root}")
    try:
        runs, _, _ = collect_runs(args.root, policies)
        rows = compare_by_run(runs, policies) if args.by_run else summarize(runs, policies)
        filename = "policy_run_summary.csv" if args.by_run else "policy_summary.csv"
        output = args.output or args.root / "analysis" / filename
        write_csv(output, rows)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.by_run:
        for run_number, group in groupby(rows, key=lambda row: row["run_number"]):
            if run_number > 1:
                print()
            print(f"{'=' * 24} Run {run_number} {'=' * 24}")
            print_table(["run", "policy", "run_id", *[label for _, label, _ in METRICS]], [
                [str(row["run_number"]), row["policy"], row["run_id"],
                 *[format_value(row[key], percentage) for key, _, percentage in METRICS]]
                for row in group
            ])
        print(f"wrote {output}")
        return
    values = []
    for row in rows:
        cells = [row["policy"], str(row["runs"])]
        for key, _, percentage in METRICS:
            measured = row[f"{key}_measured_runs"]
            cell = "N/A" if not measured else (
                f"{format_value(row[f'{key}_mean'], percentage)}±"
                f"{format_value(row[f'{key}_std'], percentage)}"
            )
            if 0 < measured < row["runs"]:
                cell += f" ({measured}/{row['runs']} runs)"
            cells.append(cell)
        values.append(cells)
    print_table(["policy", "runs", *[label for _, label, _ in METRICS]], values)
    print(f"wrote {output}")
    print()
    for row in rows:
        numeric_cells = []
        for key, _, percentage in METRICS:
            statistics = []
            for statistic in ("mean", "std"):
                value = row[f"{key}_{statistic}"]
                statistics.append(format_value(value, percentage) if math.isfinite(value) else "nan")
            numeric_cells.append("±".join(statistics))
        print(" ".join(numeric_cells))


if __name__ == "__main__":
    main()
