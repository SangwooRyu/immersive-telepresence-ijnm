"""Print pooled bandwidth statistics across all trace splits.

Run with ``conda run -n vv-sim python analyze_network_traces.py``.
Each row has equal weight; values are raw Mbps without simulator scaling,
noise, or clipping. No output files are written.
"""

import argparse
from pathlib import Path

import numpy as np


def analyze_traces(trace_dir):
    """Load time_seconds/bandwidth_mbps files recursively and print statistics."""
    if not trace_dir.is_dir():
        raise ValueError(f"Trace directory does not exist: {trace_dir}")
    paths = sorted(path for path in trace_dir.rglob("*") if path.is_file())
    if not paths:
        raise ValueError(f"No trace files found in {trace_dir}")

    bandwidths = []
    durations = []
    for path in paths:
        try:
            data = np.loadtxt(path, dtype=np.float64, ndmin=2)
        except ValueError as exc:
            raise ValueError(f"Cannot parse trace {path}: {exc}") from exc
        if data.shape[0] == 0 or data.shape[1] < 2:
            raise ValueError(f"Expected time and bandwidth columns in {path}")
        if not np.isfinite(data[:, :2]).all():
            raise ValueError(f"Non-finite timestamp or bandwidth in {path}")
        if (data[:, 1] < 0).any():
            raise ValueError(f"Negative bandwidth in {path}")
        bandwidths.append(data[:, 1])
        durations.append(float(np.ptp(data[:, 0])))

    values = np.concatenate(bandwidths)
    p1, p5, p25, median, p75, p95, p99 = np.percentile(
        values, [1, 5, 25, 50, 75, 95, 99]
    )
    mean = float(values.mean())
    std = float(values.std(ddof=0))

    print(f"Trace directory: {trace_dir.resolve()}")
    print("Scope: all files pooled, including train/validation/test")
    print(f"Trace files: {len(paths):,}")
    print(f"Bandwidth samples: {values.size:,}")
    print(f"Total observed duration (last - first timestamp): {sum(durations):,.3f} s")
    print(f"Median trace duration: {np.median(durations):,.3f} s")
    print("\nBandwidth statistics (Mbps; each sample has equal weight)")
    for label, value in [
        ("Minimum", values.min()),
        ("P1", p1),
        ("P5", p5),
        ("P25 (Q1)", p25),
        ("Median (P50)", median),
        ("Mean", mean),
        ("P75 (Q3)", p75),
        ("P95", p95),
        ("P99", p99),
        ("Maximum", values.max()),
        ("Std. dev. (population)", std),
        ("IQR (Q3 - Q1)", p75 - p25),
    ]:
        print(f"  {label:<24} {value:12.6f}")
    cv = f"{std / mean:.6f}" if mean > 0 else "N/A (zero mean)"
    print(f"  Coefficient of variation: {cv}")
    print(f"  Zero-bandwidth samples: {np.count_nonzero(values == 0):,} "
          f"({100 * np.mean(values == 0):.3f}%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "models" / "bandwidth_traces",
        help="Directory to scan recursively (default: models/bandwidth_traces)",
    )
    args = parser.parse_args()
    try:
        analyze_traces(args.trace_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
