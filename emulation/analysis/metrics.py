"""Calculate current emulation metrics without importing runtime services.

FPS is duration weighted; E2E and PSNR are sample weighted. Worst metrics
use the worst receiving client's unweighted mean of its directed peer links,
matching the old analyzer's client-level definition. Missing quality samples
are NaN, rather than measured zeros. Entirely absent links have zero FPS.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean


METRICS = (
    ("mean_rendering_fps", "FPS", False),
    ("mean_e2e_latency_ms", "E2E(ms)", False),
    ("mean_psnr", "PSNR", False),
    ("mean_psnr_last_20s", "Last 20s PSNR", False),
    ("weighted_estimated_rendering_drop_ratio", "Drop(%)", True),
    ("worst_client_peer_fps", "Worst FPS", False),
    ("worst_client_peer_e2e_latency_ms", "Worst E2E(ms)", False),
    ("worst_client_peer_psnr_last_20s", "Worst Last 20s PSNR", False),
    ("p95_window_e2e_latency_ms", "Window P95 E2E(ms)", False),
)
POLICY_ORDER = ("all-local", "self-edge", "peer-edge", "pers-edge", "all-edge", "rule-based", "drl")


def number(value: object, *, nonnegative: bool = False) -> float:
    result = float(value)
    if not math.isfinite(result) or (nonnegative and result < 0):
        raise ValueError(f"invalid metric value: {value!r}")
    return result


def measured_mean(values: list[float]) -> float:
    measured = [value for value in values if math.isfinite(value)]
    return mean(measured) if measured else math.nan


def window_p95(values: list[float]) -> float:
    """Linearly interpolated P95, giving each measured peer window equal weight."""
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * 0.95
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


@dataclass
class WeightedMean:
    total: float = 0.0
    weight: float = 0.0

    def add(self, value: object, weight: object) -> None:
        weight = number(weight, nonnegative=True)
        if weight:
            self.total += number(value) * weight
            self.weight += weight

    @property
    def value(self) -> float:
        return self.total / self.weight if self.weight else math.nan


@dataclass
class Quality:
    fps: WeightedMean = field(default_factory=WeightedMean)
    e2e: WeightedMean = field(default_factory=WeightedMean)
    psnr: WeightedMean = field(default_factory=WeightedMean)
    tail_psnr: WeightedMean = field(default_factory=WeightedMean)
    rendered: float = 0.0

    def add(self, peer: dict, duration: float, in_tail: bool) -> None:
        self.fps.add(peer["rendering_fps"], duration)
        self.e2e.add(peer.get("e2e_avg_ms"), peer["e2e_count"])
        self.psnr.add(peer.get("psnr_avg"), peer["psnr_count"])
        if in_tail:
            self.tail_psnr.add(peer.get("psnr_avg"), peer["psnr_count"])
        self.rendered += number(peer["rendered_count"], nonnegative=True)


def analyze(path: Path) -> tuple[dict, list[dict], list[dict]]:
    """Return a run summary, receiving-client rows, and directed-link rows.

    Drop = 1 - total rendered / (total generated * (client count - 1)).
    Generated and rendered counters are per-window, not cumulative queue drops.
    The tail ends at the last telemetry timestamp, ignoring avatar_sync events.
    Only recorded windows contribute; an unlogged final window is excluded.
    """
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if record.get("record_type") is not None:
                    continue
                telemetry = record.get("telemetry", record)
                if "peer_quality" not in telemetry:
                    raise ValueError("expected current emulation peer_quality telemetry")
                client = str(record.get("client_id", telemetry.get("client_id", "")))
                if not client:
                    raise ValueError("missing client_id")
                timestamp = number(record.get("timestamp_ms", telemetry.get("timestamp_ms")))
                records.append((timestamp, client, telemetry, line_number))
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not records:
        raise ValueError(f"no telemetry records in {path}")
    records.sort(key=lambda row: row[0])
    tail_start = records[-1][0] - 20_000.0
    client_ids = {row[1] for row in records}
    generated = {client: 0.0 for client in client_ids}
    links: dict[tuple[str, str], Quality] = {}
    overall = Quality()
    window_e2e_values = []
    for timestamp, observer, telemetry, line_number in records:
        try:
            duration = number(telemetry["window_sec"], nonnegative=True)
            if duration <= 0:
                raise ValueError("window_sec must be positive for FPS weighting")
            generated[observer] += number(telemetry["self"]["generated"], nonnegative=True)
            for source, peer in telemetry["peer_quality"].items():
                source = str(source)
                if source not in client_ids or source == observer:
                    raise ValueError(f"invalid peer source {source!r} for {observer!r}")
                links.setdefault((observer, source), Quality()).add(peer, duration, timestamp >= tail_start)
                overall.add(peer, duration, timestamp >= tail_start)
                if number(peer["e2e_count"], nonnegative=True) > 0:
                    window_e2e_values.append(number(peer["e2e_avg_ms"]))
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc

    peer_rows = []
    for observer in sorted(client_ids):
        for source in sorted(client_ids - {observer}):
            quality = links.get((observer, source), Quality())
            expected = generated[source]
            peer_rows.append({
                "run_id": path.parent.name,
                "observer_client_id": observer,
                "source_client_id": source,
                "mean_rendering_fps": quality.fps.value if quality.fps.weight else 0.0,
                "mean_e2e_latency_ms": quality.e2e.value,
                "mean_psnr": quality.psnr.value,
                "mean_psnr_last_20s": quality.tail_psnr.value,
                "source_generated_count": expected,
                "rendered_count": quality.rendered,
                "drop_ratio": 1.0 - quality.rendered / expected if expected else math.nan,
                "rendering_window_sec": quality.fps.weight,
                "e2e_sample_count": quality.e2e.weight,
                "psnr_sample_count": quality.psnr.weight,
                "psnr_last_20s_sample_count": quality.tail_psnr.weight,
            })
    quality_fields = ("mean_rendering_fps", "mean_e2e_latency_ms", "mean_psnr", "mean_psnr_last_20s")
    client_rows = []
    for client in sorted(client_ids):
        peers = [row for row in peer_rows if row["observer_client_id"] == client]
        client_rows.append({
            "run_id": path.parent.name, "client_id": client,
            "self_generated_count": generated[client],
            **{key: measured_mean([row[key] for row in peers]) for key in quality_fields},
        })

    def worst(key: str, largest: bool = False) -> float:
        values = [row[key] for row in client_rows if math.isfinite(row[key])]
        return (max(values) if largest else min(values)) if values else math.nan

    expected = sum(generated.values()) * (len(client_ids) - 1)
    summary = {
        "run_id": path.parent.name, "client_count": len(client_ids),
        "mean_rendering_fps": overall.fps.value,
        "mean_e2e_latency_ms": overall.e2e.value,
        "mean_psnr": overall.psnr.value,
        "mean_psnr_last_20s": overall.tail_psnr.value,
        "weighted_estimated_rendering_drop_ratio": 1.0 - overall.rendered / expected if expected else math.nan,
        "worst_client_peer_fps": worst("mean_rendering_fps"),
        "worst_client_peer_e2e_latency_ms": worst("mean_e2e_latency_ms", largest=True),
        "worst_client_peer_psnr_last_20s": worst("mean_psnr_last_20s"),
        "expected_render_count": expected, "rendered_frame_count": overall.rendered,
        "e2e_sample_count": overall.e2e.weight,
        "psnr_sample_count": overall.psnr.weight,
        "psnr_last_20s_sample_count": overall.tail_psnr.weight,
        "p95_window_e2e_latency_ms": window_p95(window_e2e_values),
    }
    return summary, client_rows, peer_rows


def discover_policies(root: Path) -> list[str]:
    discovered = {path.parent.parent.name for path in root.glob("*/*/metrics.jsonl")}
    return [name for name in POLICY_ORDER if name in discovered] + sorted(discovered - set(POLICY_ORDER))
