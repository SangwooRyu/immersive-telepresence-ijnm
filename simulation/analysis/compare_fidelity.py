"""Compare peer FPS and E2E latency from <root>/<policy>/<run>/metrics.jsonl.

FPS is weighted by telemetry duration, E2E by sample count. Standard deviation
is computed across the repeated run means.
Errors and overall fidelity use unrounded policy means, with equal weight per
placement. APE is relative to emulation. Undefined percentages (zero reference)
and correlations (fewer than two placements or constant inputs) are NaN.
Missing data is displayed as N/A and excluded from each metric's summary.
"""

from __future__ import annotations

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import pearsonr, spearmanr


DEFAULT_POLICIES = ("all-local", "self-edge", "peer-edge", "pers-edge", "all-edge", "mixed-1", "mixed-2", "mixed-3", "mixed-4")
FIELDS = ("Policy", "Emu. FPS", "Emu. E2E", "Sim. FPS", "Sim. E2E",
          "FPS AE", "E2E AE", "FPS APE", "E2E APE")
SUMMARY_FIELDS = ("Metric", "MAE", "MAPE", "Pearson Corr.", "Spearman Corr.")


def read_run(path: Path) -> tuple[float, float]:
    """Read one run's peer FPS and E2E latency (ms)."""
    fps_total = fps_weight = e2e_total = e2e_weight = 0.0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            telemetry = record.get("telemetry", record)
            window_sec = float(telemetry.get("window_sec", 0.0))
            peers = telemetry.get("peer_quality", telemetry.get("peer", {}))
            for peer in peers.values():
                weight = window_sec if window_sec > 0 else float(
                    peer.get("rendered_count", peer.get("rendering_sample_count", 0))
                )
                if peer.get("rendering_fps") is not None:
                    fps_total += float(peer["rendering_fps"]) * weight
                    fps_weight += weight
                count = float(peer.get("e2e_count", peer.get("latency_sample_count", 0)))
                if peer.get("e2e_avg_ms") is not None:
                    e2e_total += float(peer["e2e_avg_ms"]) * count
                    e2e_weight += count
    return (fps_total / fps_weight if fps_weight else float("nan"),
            e2e_total / e2e_weight if e2e_weight else float("nan"))


def summarize(root: Path, policy: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    paths = sorted((root / policy).glob("*/metrics.jsonl"))
    runs = [read_run(path) for path in paths]
    return (tuple(fps for fps, _ in runs if isfinite(fps)),
            tuple(e2e for _, e2e in runs if isfinite(e2e)))


def _format(values: tuple[float, ...]) -> str:
    if not values:
        return "N/A"
    std = stdev(values) if len(values) > 1 else 0.0
    return f"{mean(values):.2f}±{std:.2f}"


def _ape(emulation: float, simulation: float) -> float:
    return abs(simulation - emulation) / abs(emulation) * 100 if emulation else float("nan")


def fidelity_summary(
    emulation: list[tuple[float, float]],
    simulation: list[tuple[float, float]],
) -> list[dict[str, str]]:
    rows = []
    for index, metric in enumerate(("FPS", "E2E")):
        pairs = [(emu[index], sim[index]) for emu, sim in zip(emulation, simulation)
                 if isfinite(emu[index]) and isfinite(sim[index])]
        if not pairs:
            rows.append(dict(zip(SUMMARY_FIELDS, (metric, "N/A", "N/A", "N/A", "N/A"))))
            continue
        reference, predicted = zip(*pairs)
        mae = mean(abs(sim - emu) for emu, sim in zip(reference, predicted))
        mape = mean(_ape(emu, sim) for emu, sim in zip(reference, predicted))
        pearson = spearman = float("nan")
        if len(reference) > 1 and len(set(reference)) > 1 and len(set(predicted)) > 1:
            pearson = pearsonr(reference, predicted).statistic
            spearman = spearmanr(reference, predicted).statistic
        rows.append(dict(zip(SUMMARY_FIELDS, (
            metric, f"{mae:.2f}", f"{mape:.2f}%", f"{pearson:.4f}", f"{spearman:.4f}",
        ))))
    return rows


def compare(
    simulation_root: Path,
    emulation_root: Path,
    policies: tuple[str, ...] = DEFAULT_POLICIES,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    rows = []
    emulation_means = []
    simulation_means = []
    for policy in policies:
        emulation_fps, emulation_e2e = summarize(emulation_root, policy)
        simulation_fps, simulation_e2e = summarize(simulation_root, policy)
        emu_fps, emu_e2e = (mean(values) if values else float("nan")
                            for values in (emulation_fps, emulation_e2e))
        sim_fps, sim_e2e = (mean(values) if values else float("nan")
                            for values in (simulation_fps, simulation_e2e))
        emulation_means.append((emu_fps, emu_e2e))
        simulation_means.append((sim_fps, sim_e2e))
        errors = []
        for emu, sim in ((emu_fps, sim_fps), (emu_e2e, sim_e2e)):
            errors.append((f"{abs(sim - emu):.2f}", f"{_ape(emu, sim):.2f}%")
                          if isfinite(emu) and isfinite(sim) else ("N/A", "N/A"))
        rows.append(dict(zip(FIELDS, (
            policy, _format(emulation_fps), _format(emulation_e2e),
            _format(simulation_fps), _format(simulation_e2e),
            errors[0][0], errors[1][0], errors[0][1], errors[1][1],
        ))))
    return rows, fidelity_summary(emulation_means, simulation_means)


def print_table(rows: list[dict[str, str]], fields: tuple[str, ...]) -> None:
    widths = [max(len(field), *(len(row[field]) for row in rows)) for field in fields]
    separator = "+-" + "-+-".join("-" * width for width in widths) + "-+"
    print(separator)
    print("| " + " | ".join(field.ljust(width) for field, width in zip(fields, widths)) + " |")
    print(separator)
    for row in rows:
        cells = [row[fields[0]].ljust(widths[0])]
        cells.extend(row[field].rjust(width) for field, width in zip(fields[1:], widths[1:]))
        print("| " + " | ".join(cells) + " |")
    print(separator)


def write_csv(path: Path, rows: list[dict[str, str]], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare peer FPS and E2E latency (ms)")
    parser.add_argument("--simulation", type=Path, default=Path("runs/simulation/fidelity_metrics"))
    parser.add_argument("--emulation", type=Path, default=Path("runs/emulation"))
    parser.add_argument("--output", type=Path, default=Path("runs/simulation/emulation_fidelity_comparison.csv"))
    parser.add_argument("--summary-output", type=Path,
                        help="Summary CSV path (default: <output stem>_summary.csv)")
    parser.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES, metavar="POLICY")
    args = parser.parse_args()
    rows, summary = compare(args.simulation, args.emulation, tuple(args.policies))
    print_table(rows, FIELDS)
    print("\nOverall fidelity (across placement means)")
    print_table(summary, SUMMARY_FIELDS)
    print()
    for row in rows:
        print(" ".join(row[field] for field in FIELDS[1:]))
    write_csv(args.output, rows, FIELDS)
    summary_output = args.summary_output or args.output.with_name(f"{args.output.stem}_summary.csv")
    write_csv(summary_output, summary, SUMMARY_FIELDS)


if __name__ == "__main__":
    main()
