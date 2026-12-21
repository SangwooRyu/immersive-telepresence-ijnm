"""Export run, client, and directed-peer emulation metrics to CSV."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from emulation.analysis.metrics import METRICS, analyze, discover_policies


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows to export to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def format_value(value: float, percentage: bool = False) -> str:
    if not math.isfinite(value):
        return "N/A"
    return f"{value * 100 if percentage else value:.2f}"


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(header), *(len(row[index]) for row in rows)) for index, header in enumerate(headers)]
    for row in [headers, ["-" * width for width in widths], *rows]:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)))


def collect_runs(root: Path, policies: list[str]) -> tuple[list[dict], list[dict], list[dict]]:
    summaries, clients, peers = [], [], []
    for policy in policies:
        paths = sorted((root / policy).glob("*/metrics.jsonl"))
        if not paths:
            raise ValueError(f"no metrics.jsonl runs found for policy {policy!r} below {root}")
        for path in paths:
            summary, client_rows, peer_rows = analyze(path)
            summaries.append({"policy": policy, **summary})
            clients.extend({"policy": policy, **row} for row in client_rows)
            peers.extend({"policy": policy, **row} for row in peer_rows)
    return summaries, clients, peers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "--metrics-root", dest="root", type=Path, default=Path("runs/emulation"))
    parser.add_argument("--output", type=Path, help="output directory (default: <input>/analysis)")
    parser.add_argument("--policies", nargs="+")
    args = parser.parse_args()
    policies = args.policies or discover_policies(args.root)
    if not policies:
        parser.error(f"no policy runs found below {args.root}")
    try:
        summaries, clients, peers = collect_runs(args.root, policies)
        output = args.output or args.root / "analysis"
        write_csv(output / "run_summary.csv", summaries)
        write_csv(output / "client_summary.csv", clients)
        if peers:
            write_csv(output / "peer_summary.csv", peers)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print_table(["policy", "run", *[label for _, label, _ in METRICS]], [
        [row["policy"], row["run_id"], *[format_value(row[key], percentage) for key, _, percentage in METRICS]]
        for row in summaries
    ])
    print(f"wrote CSV summaries to {output}")


if __name__ == "__main__":
    main()
