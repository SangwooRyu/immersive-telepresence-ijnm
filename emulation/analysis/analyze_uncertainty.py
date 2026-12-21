"""Report paired run differences and two-sided Student t 95% confidence intervals."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

from emulation.analysis.analyze_policy import compare_by_run
from emulation.analysis.analyze_runs import write_csv
from emulation.analysis.metrics import analyze


DEFAULT_ROOT = Path("runs/emulation/ijnm-rev/dynamic")
BASELINES = ("all-local", "self-edge", "peer-edge", "pers-edge", "all-edge", "rule-based")
LABELS = {policy: policy.capitalize() for policy in BASELINES}
METRICS = (
    ("mean_rendering_fps", "FPS", "FPS"),
    ("mean_e2e_latency_ms", "Mean E2E latency", "ms"),
)


def paired_differences(run_rows: list[dict], drl_policy: str) -> list[dict]:
    """Pair chronological run ranks, requiring complete, equally sized groups.

    Rank pairing assumes corresponding ranks represent comparable evaluation
    conditions; timestamps identify order, not proof of experimental pairing.
    """
    policies = [drl_policy, *BASELINES]
    ranked = compare_by_run(run_rows, policies)
    groups = {policy: {row["run_number"]: row for row in ranked
                       if row["policy"] == policy} for policy in policies}
    counts = {policy: len(rows) for policy, rows in groups.items()}
    if min(counts.values()) < 2 or len(set(counts.values())) != 1:
        raise ValueError(f"paired 95% CIs require equal run counts of at least 2: {counts}")
    pairs = []
    for baseline in BASELINES:
        for number, drl in groups[drl_policy].items():
            other = groups[baseline][number]
            for key, _, unit in METRICS:
                if not all(math.isfinite(row[key]) for row in (drl, other)):
                    raise ValueError(f"missing {key} for run {number}: {drl_policy} / {baseline}")
                pairs.append({
                    "drl_policy": drl_policy, "baseline": baseline,
                    "run_number": number, "drl_run_id": drl["run_id"],
                    "baseline_run_id": other["run_id"], "metric": key, "unit": unit,
                    "drl_value": drl[key], "baseline_value": other[key],
                    "difference": drl[key] - other[key],
                })
    return pairs


def summarize(pairs: list[dict]) -> list[dict]:
    rows = []
    for baseline in BASELINES:
        for key, _, unit in METRICS:
            values = [row["difference"] for row in pairs
                      if row["baseline"] == baseline and row["metric"] == key]
            n = len(values)
            if n < 2:
                raise ValueError(f"at least 2 paired differences required: {baseline} / {key}")
            average = mean(values)
            sd = stdev(values)
            se = sd / math.sqrt(n)
            half_width = float(t.ppf(0.975, df=n - 1)) * se
            rows.append({
                "drl_policy": pairs[0]["drl_policy"], "baseline": baseline,
                "metric": key, "unit": unit, "n_pairs": n,
                "mean_difference": average, "sample_std": sd, "standard_error": se,
                "ci95_low": average - half_width, "ci95_high": average + half_width,
            })
    return rows


def markdown_table(rows: list[dict]) -> str:
    lookup = {(row["baseline"], row["metric"]): row for row in rows}
    headers = ["Baseline", "FPS difference [95% CI]", "Mean E2E difference [95% CI] (ms)"]
    body = []
    for baseline in BASELINES:
        cells = [LABELS[baseline]]
        for key, _, _ in METRICS:
            row = lookup[baseline, key]
            cells.append(f"{row['mean_difference']:+.2f} "
                         f"[{row['ci95_low']:.2f}, {row['ci95_high']:.2f}]")
        body.append(cells)
    widths = [max(len(row[index]) for row in [headers, *body])
              for index in range(len(headers))]
    separator = ["-" * width for width in widths]
    lines = ["| " + " | ".join(cell.ljust(width) for cell, width in zip(row, widths)) + " |"
             for row in [headers, separator, *body]]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "--metrics-root", dest="root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, help="output directory (default: <input>/analysis)")
    parser.add_argument("--drl-policy", default="drl-psnr-h")
    args = parser.parse_args()
    if args.drl_policy in BASELINES:
        parser.error(f"--drl-policy must differ from the baselines: {', '.join(BASELINES)}")
    try:
        runs = []
        for policy in (args.drl_policy, *BASELINES):
            paths = sorted((args.root / policy).glob("*/metrics.jsonl"))
            if not paths:
                raise ValueError(f"no metrics.jsonl runs found for {policy!r} below {args.root}")
            for path in paths:
                summary, _, _ = analyze(path)
                runs.append({"policy": policy, **summary})
        pairs = paired_differences(runs, args.drl_policy)
        summary = summarize(pairs)
        table = markdown_table(summary)
        notes = (
            f"DRL: `{args.drl_policy}`; {summary[0]['n_pairs']} paired runs per comparison.\n\n"
            "Pairs follow chronological run rank within each policy, assuming matched "
            "evaluation conditions. Each run has equal weight. FPS is duration weighted "
            "within a run; E2E is sample weighted within a run.\n\n"
            "95% CI = mean(DRL − baseline) ± t(0.975, n − 1) × "
            "sample_std(DRL − baseline) / sqrt(n).\n"
        )
        output = args.output or args.root / "analysis"
        write_csv(output / "uncertainty_pairs.csv", pairs)
        write_csv(output / "uncertainty_summary.csv", summary)
        (output / "uncertainty_table.md").write_text(table + "\n\n" + notes, encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(table)
    print(f"\n{notes}")
    print(f"wrote uncertainty_pairs.csv, uncertainty_summary.csv, uncertainty_table.md to {output}")


if __name__ == "__main__":
    main()
