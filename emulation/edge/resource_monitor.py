"""Edge-side aggregation of client telemetry and edge resource snapshots."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
import time
from typing import Any, TextIO

from emulation.common import now_ms
from emulation.common.resources import MachineResourceMonitor, bytes_per_window_to_mbps
from emulation.common.terminal import TerminalColor


@dataclass
class ClientTelemetryState:
    """Bounded telemetry history owned by one client."""

    history: deque[dict[str, Any]]


@dataclass
class UplinkWindow:
    """Application payload bytes received by Edge since the prior collection."""

    started_at: float = field(default_factory=time.monotonic)
    bytes_by_client: dict[str, int] = field(default_factory=dict)

    def record(self, client_id: str, num_bytes: int) -> None:
        self.bytes_by_client[client_id] = self.bytes_by_client.get(client_id, 0) + max(
            0,
            int(num_bytes),
        )

    def consume(self) -> dict[str, Any]:
        now = time.monotonic()
        elapsed_sec = max(now - self.started_at, 1e-6)
        bytes_by_client = dict(self.bytes_by_client)
        self.started_at = now
        self.bytes_by_client.clear()
        return {
            "window_sec": elapsed_sec,
            "uplink_window_bytes_by_client": bytes_by_client,
            "uplink_mbps_by_client": {
                client_id: bytes_per_window_to_mbps(num_bytes, elapsed_sec)
                for client_id, num_bytes in bytes_by_client.items()
            },
        }


@dataclass
class SessionQualityTotals:
    """Cumulative quality totals from every received telemetry window."""

    source_frames_by_client: Counter[str] = field(default_factory=Counter)
    rendered_by_link: Counter[tuple[str, str]] = field(default_factory=Counter)
    rendering_fps_time_total: float = 0.0
    rendering_window_sec: float = 0.0
    rendering_sample_count: int = 0
    e2e_total_ms: float = 0.0
    e2e_sample_count: int = 0
    psnr_total: float = 0.0
    psnr_sample_count: int = 0

    def record(self, rendering_client_id: str, telemetry: dict[str, Any]) -> None:
        window_sec = max(0.0, _number(telemetry.get("window_sec", 0.0)))
        peer_rows = [
            dict(metrics)
            for metrics in dict(telemetry.get("peer_quality", {})).values()
            if isinstance(metrics, dict)
        ]
        self.source_frames_by_client[rendering_client_id] += _self_frame_count(telemetry)
        peer_quality = dict(telemetry.get("peer_quality", {}))
        for source_client_id, metrics in peer_quality.items():
            if isinstance(metrics, dict):
                self.rendered_by_link[(str(source_client_id), rendering_client_id)] += max(
                    0,
                    int(_number(metrics.get("rendered_count", 0))),
                )
        for metrics in peer_rows:
            rendered = max(0, int(_number(metrics.get("rendered_count", 0))))
            self.rendering_sample_count += rendered
            if window_sec:
                self.rendering_fps_time_total += _number(metrics.get("rendering_fps", 0.0)) * window_sec
                self.rendering_window_sec += window_sec
            else:
                self.rendering_fps_time_total += rendered
                self.rendering_window_sec += rendered
            e2e_count = max(0, int(_number(metrics.get("e2e_count", 0))))
            self.e2e_total_ms += _number(metrics.get("e2e_avg_ms", 0.0)) * e2e_count
            self.e2e_sample_count += e2e_count
            psnr_count = max(0, int(_number(metrics.get("psnr_count", 0))))
            self.psnr_total += _number(metrics.get("psnr_avg", 0.0)) * psnr_count
            self.psnr_sample_count += psnr_count

    def summary(self, client_ids: set[str]) -> dict[str, float | int]:
        expected, rendered = self._rendering_totals(client_ids)
        survival_ratio = rendered / expected if expected else 0.0
        return {
            "client_count": len(client_ids),
            "expected_render_count": expected,
            "rendered_frame_count": rendered,
            "rendering_survival_ratio": survival_ratio,
            "peer_rendering_drop_ratio": 1.0 - survival_ratio if expected else 0.0,
            "avg_rendering_fps": (
                self.rendering_fps_time_total / self.rendering_window_sec
                if self.rendering_window_sec else 0.0
            ),
            "rendering_sample_count": self.rendering_sample_count,
            "avg_e2e_ms": self.e2e_total_ms / self.e2e_sample_count if self.e2e_sample_count else 0.0,
            "e2e_sample_count": self.e2e_sample_count,
            "avg_psnr": self.psnr_total / self.psnr_sample_count if self.psnr_sample_count else 0.0,
            "psnr_sample_count": self.psnr_sample_count,
        }

    def link_summaries(self, client_ids: set[str]) -> list[dict[str, float | int | str]]:
        """Return source-to-rendering-client survival totals for every peer link."""
        summaries = []
        for source_client_id in sorted(client_ids):
            source_frame_count = self.source_frames_by_client[source_client_id]
            for rendering_client_id in sorted(client_ids - {source_client_id}):
                rendered = self.rendered_by_link[(source_client_id, rendering_client_id)]
                survival_ratio = rendered / source_frame_count if source_frame_count else 0.0
                summaries.append({
                    "source_client_id": source_client_id,
                    "rendering_client_id": rendering_client_id,
                    "source_frame_count": source_frame_count,
                    "rendered_count": rendered,
                    "survival_ratio": survival_ratio,
                    "drop_ratio": 1.0 - survival_ratio if source_frame_count else 0.0,
                })
        return summaries

    def _rendering_totals(self, client_ids: set[str]) -> tuple[int, int]:
        expected = 0
        rendered = 0
        for source_client_id in client_ids:
            source_frame_count = self.source_frames_by_client[source_client_id]
            for rendering_client_id in client_ids - {source_client_id}:
                expected += source_frame_count
                rendered += self.rendered_by_link[(source_client_id, rendering_client_id)]
        return expected, rendered


@dataclass
class EdgeMonitorState:
    """Grouped mutable state to keep monitor ownership explicit and compact."""

    clients: dict[str, ClientTelemetryState] = field(default_factory=dict)
    edge_history: deque[dict[str, Any]] = field(default_factory=deque)
    uplink: UplinkWindow = field(default_factory=UplinkWindow)
    latest_uplink: dict[str, Any] = field(default_factory=dict)
    uplink_history: deque[dict[str, Any]] = field(default_factory=deque)
    summary_records: list[dict[str, Any]] = field(default_factory=list)


class ResourceMonitor:
    """Store bounded client telemetry with edge resource and uplink context."""

    def __init__(
        self,
        client_window_size: int = 5,
        log_interval_sec: float = 5.0,
        machine_monitor: MachineResourceMonitor | None = None,
        telemetry_path: Path | None = None,
        telemetry_interval_sec: float = 1.0,
    ) -> None:
        if client_window_size <= 0:
            raise ValueError("client telemetry window size must be greater than zero")
        if log_interval_sec <= 0:
            raise ValueError("resource log interval must be greater than zero")
        if telemetry_interval_sec <= 0:
            raise ValueError("telemetry interval must be greater than zero")
        self.client_window_size = client_window_size
        self.log_interval_sec = log_interval_sec
        self.telemetry_interval_sec = telemetry_interval_sec
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._machine_monitor = machine_monitor or MachineResourceMonitor()
        self._state = EdgeMonitorState(
            edge_history=deque(maxlen=client_window_size),
            uplink_history=deque(maxlen=client_window_size),
        )
        self._telemetry_path = telemetry_path
        self._telemetry_stream: TextIO | None = None
        if telemetry_path is not None:
            telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            self._telemetry_stream = telemetry_path.open("a", encoding="utf-8", buffering=1)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._lock:
            self._state.uplink = UplinkWindow()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="edge-resource-monitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def close(self) -> None:
        """Flush and close the append-only evaluation telemetry file."""
        with self._lock:
            if self._telemetry_stream is not None:
                self._telemetry_stream.close()
                self._telemetry_stream = None

    def record_client_telemetry(
        self,
        client_id: str,
        telemetry: dict[str, Any],
        session_id: str = "",
    ) -> dict[str, int | str]:
        """Attach Edge context and retain one client telemetry sample."""
        if not client_id:
            raise ValueError("client_id is required")
        edge_resources = self.edge_snapshot()
        sample = {
            **dict(telemetry),
            "client_id": client_id,
            "session_id": session_id or str(telemetry.get("session_id", "")),
            "edge_received_ms": now_ms(),
            "edge_resources": edge_resources,
        }
        with self._lock:
            state = self._state.clients.get(client_id)
            if state is None:
                state = ClientTelemetryState(history=deque(maxlen=self.client_window_size))
                self._state.clients[client_id] = state
            # Concurrent RPCs may finish out of order; retain the newest windows.
            state.history = deque(
                sorted([*state.history, sample],
                       key=lambda row: row.get("timestamp_ms", row["edge_received_ms"])),
                maxlen=self.client_window_size,
            )
            record = {
                "client_id": client_id,
                "timestamp_ms": sample.get("timestamp_ms", sample["edge_received_ms"]),
                "telemetry": sample,
            }
            self._append_record_locked(record)
            return {
                "client_id": client_id,
                "samples": len(state.history),
                "window_size": self.client_window_size,
            }

    def record_avatar_sync(
        self,
        client_id: str,
        avatar_version: int,
        training_iteration: int,
    ) -> None:
        """Append the state carried by one accepted AvatarStream sync."""
        if not client_id:
            raise ValueError("client_id is required")
        if avatar_version < 0 or training_iteration < 0:
            raise ValueError("avatar sync values cannot be negative")
        with self._lock:
            self._append_record_locked({
                "record_type": "avatar_sync",
                "client_id": client_id,
                "timestamp_ms": now_ms(),
                "avatar_sync": {
                    "version": avatar_version,
                    "training_iteration": training_iteration,
                },
            })

    def record_placement_decision(self, client_id: str, decision: dict[str, Any]) -> None:
        """Append one placement published by Edge, including unchanged decisions."""
        with self._lock:
            self._append_record_locked({
                "record_type": "placement_decision",
                "client_id": client_id,
                "timestamp_ms": now_ms(),
                "decision": decision,
            })

    def record_uplink_bytes(self, client_id: str, num_bytes: int) -> None:
        """Record application bytes received by Edge from one client."""
        with self._lock:
            self._state.uplink.record(client_id or "unknown-client", num_bytes)

    def collect_uplink(self) -> dict[str, Any]:
        """Finalize the current Edge uplink window and reset its byte counters."""
        with self._lock:
            self._state.latest_uplink = self._state.uplink.consume()
            self._state.latest_uplink["timestamp_ms"] = now_ms()
            self._state.uplink_history.append(self._state.latest_uplink)
            return dict(self._state.latest_uplink)

    def latest_uplink(self) -> dict[str, Any]:
        """Read the completed uplink window without resetting counters."""
        with self._lock:
            return dict(self._state.latest_uplink)

    def uplink_history(self) -> list[dict[str, Any]]:
        """Read telemetry-period uplink windows, including idle windows."""
        with self._lock:
            return list(self._state.uplink_history)

    def edge_snapshot(self) -> dict[str, float | bool | str | int]:
        """Return a fresh instantaneous Edge host resource sample."""
        return self._machine_monitor.snapshot(timestamp_ms=now_ms()).to_dict()

    def latest_client_samples(self) -> dict[str, dict[str, Any]]:
        """Return the newest telemetry sample for each reporting client."""
        with self._lock:
            return {
                client_id: dict(state.history[-1])
                for client_id, state in self._state.clients.items()
                if state.history
            }

    def client_history(self, client_id: str) -> list[dict[str, Any]]:
        """Return the bounded telemetry history for one client."""
        with self._lock:
            state = self._state.clients.get(client_id)
            return list(state.history) if state is not None else []

    def edge_history(self) -> list[dict[str, Any]]:
        """Return edge snapshots collected at the telemetry interval.

        This is an observation read API for Edge policies; it does not collect
        or mutate monitor state.
        """
        with self._lock:
            return list(self._state.edge_history)

    def snapshot(self) -> dict[str, Any]:
        """Expose current Edge resources, client histories, and uplink state."""
        with self._lock:
            return {
                "edge_resources": self.edge_snapshot(),
                "clients": {
                    client_id: list(state.history)
                    for client_id, state in self._state.clients.items()
                },
                "uplink": dict(self._state.latest_uplink),
                "client_window_size": self.client_window_size,
            }

    def latest_aggregate(self) -> dict[str, float | int]:
        """Aggregate the newest sample from every client for fleet reporting.

        Resource and self-FPS values are equally weighted per reporting client.
        E2E and PSNR use their telemetry sample counts as weights, matching the
        legacy evaluation's quality aggregation.
        """
        latest = self.latest_client_samples()
        samples = list(latest.values())
        if not samples:
            return _empty_aggregate()

        self_metrics = [dict(sample.get("self", {})) for sample in samples]
        peer_rows = [
            dict(metrics)
            for sample in samples
            for metrics in dict(sample.get("peer_quality", {})).values()
            if isinstance(metrics, dict)
        ]
        e2e_total, e2e_count = _weighted_total(peer_rows, "e2e_avg_ms", "e2e_count")
        psnr_total, psnr_count = _weighted_total(peer_rows, "psnr_avg", "psnr_count")
        expected, rendered = _latest_rendering_totals(latest)
        survival_ratio = rendered / expected if expected else 0.0
        return {
            "client_count": len(samples),
            "expected_render_count": expected,
            "rendered_frame_count": rendered,
            "rendering_survival_ratio": survival_ratio,
            "peer_rendering_drop_ratio": 1.0 - survival_ratio if expected else 0.0,
            "avg_self_fps": _mean([_number(row.get("fps", 0.0)) for row in self_metrics]),
            "avg_rendering_fps": _mean([_number(row.get("rendering_fps", 0.0)) for row in peer_rows]),
            "peer_stream_count": len(peer_rows),
            "avg_e2e_ms": e2e_total / e2e_count if e2e_count else 0.0,
            "e2e_sample_count": e2e_count,
            "avg_psnr": psnr_total / psnr_count if psnr_count else 0.0,
            "psnr_sample_count": psnr_count,
        }

    def session_quality_summary(self) -> dict[str, float | int]:
        """Evaluate all saved telemetry records at experiment completion."""
        with self._lock:
            return self._evaluate_records_locked()[0]

    def session_link_summaries(self) -> list[dict[str, float | int | str]]:
        """Return all directed peer-rendering links for the experiment."""
        with self._lock:
            return self._evaluate_records_locked()[1]

    def format_session_quality_summary(self) -> str:
        """Format the legacy-compatible all-window quality summary at shutdown."""
        quality = self.session_quality_summary()
        link_lines = [
            "  "
            f"{link['source_client_id']} -> {link['rendering_client_id']}: "
            f"source_frames={int(link['source_frame_count'])} "
            f"rendered={int(link['rendered_count'])} "
            f"survival={float(link['survival_ratio']):.1%} "
            f"drop={float(link['drop_ratio']):.1%}"
            for link in self.session_link_summaries()
        ]
        return (
            "[EdgeResourceMonitor] Session quality (entire experiment): "
            f"clients={int(quality['client_count'])} "
            f"drop_ratio={float(quality['peer_rendering_drop_ratio']):.1%} "
            f"avg_rendering_fps={float(quality['avg_rendering_fps']):.2f} "
            f"(n={int(quality['rendering_sample_count'])}) "
            f"avg_e2e={float(quality['avg_e2e_ms']):.2f}ms "
            f"(n={int(quality['e2e_sample_count'])}) "
            f"avg_psnr={float(quality['avg_psnr']):.2f}dB "
            f"(n={int(quality['psnr_sample_count'])})"
            f" mean_psnr_last_20s={float(quality['mean_psnr_last_20s']):.2f}dB "
            f"(n={int(quality['psnr_last_20s_sample_count'])})"
            + _format_avatar_sync_iterations(quality["avatar_sync_iterations"])
            + ("\n[EdgeResourceMonitor] Peer rendering links:\n" + "\n".join(link_lines)
               if link_lines else "")
        )

    def _evaluate_records_locked(
        self,
    ) -> tuple[dict[str, float | int], list[dict[str, float | int | str]]]:
        records = self._stored_records_locked()
        quality_records = [record for record in records if record.get("record_type") is None]
        totals = SessionQualityTotals()
        client_ids: set[str] = set()
        for record in quality_records:
            telemetry = dict(record.get("telemetry", record))
            client_id = str(record.get("client_id", telemetry.get("client_id", "")))
            if client_id:
                client_ids.add(client_id)
                totals.record(client_id, telemetry)

        summary = totals.summary(client_ids)
        end_timestamp_ms = max((_record_timestamp_ms(record) for record in quality_records), default=0.0)
        tail_start_ms = end_timestamp_ms - 20_000.0
        tail_rows = [
            dict(metrics)
            for record in quality_records
            if _record_timestamp_ms(record) >= tail_start_ms
            for metrics in dict(dict(record.get("telemetry", record)).get("peer_quality", {})).values()
            if isinstance(metrics, dict)
        ]
        tail_total, tail_count = _weighted_total(tail_rows, "psnr_avg", "psnr_count")
        summary.update({
            "mean_psnr_last_20s": tail_total / tail_count if tail_count else 0.0,
            "psnr_last_20s_sample_count": tail_count,
            "avatar_sync_iterations": _latest_avatar_sync_iterations(records),
        })
        return summary, totals.link_summaries(client_ids)

    def _stored_records_locked(self) -> list[dict[str, Any]]:
        if self._telemetry_path is None:
            return list(self._state.summary_records)
        if self._telemetry_stream is not None:
            self._telemetry_stream.flush()
        with self._telemetry_path.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]

    def _append_record_locked(self, record: dict[str, Any]) -> None:
        if self._telemetry_stream is not None:
            self._telemetry_stream.write(json.dumps(record) + "\n")
        else:
            self._state.summary_records.append(record)

    def _run(self) -> None:
        next_sample = time.monotonic() + self.telemetry_interval_sec
        next_log = time.monotonic() + self.log_interval_sec
        while not self._stop_event.wait(max(0.0, min(next_sample, next_log) - time.monotonic())):
            now = time.monotonic()
            if now >= next_sample:
                edge_resources = self.edge_snapshot()
                with self._lock:
                    self._state.edge_history.append(edge_resources)
                self.collect_uplink()
                next_sample = now + self.telemetry_interval_sec
            if now < next_log:
                continue
            next_log = now + self.log_interval_sec
            message = self._format_log(
                edge_resources=self.edge_snapshot(),
                uplink=self.latest_uplink(),
                clients=self.latest_client_samples(),
                aggregate=self.latest_aggregate(),
            )
            print(f"{TerminalColor.CYAN}{message}{TerminalColor.RESET}", flush=True)

    def _format_log(
        self,
        edge_resources: dict[str, float | bool | str | int],
        uplink: dict[str, Any],
        clients: dict[str, dict[str, Any]],
        aggregate: dict[str, float | int],
    ) -> str:
        """Format Edge and latest client state in stable, readable groups."""
        lines = [
            "[EdgeResourceMonitor]",
            (
                "  Edge resources (instant): "
                f"cpu={float(edge_resources.get('cpu_util', 0.0)):.1f}% "
                f"gpu={float(edge_resources.get('gpu_util', 0.0)):.1f}% "
                f"ram={float(edge_resources.get('ram_used_mb', 0.0)):.1f}MB "
                f"vram={float(edge_resources.get('vram_used_mb', 0.0)):.1f}MB"
            ),
            f"  Client uplink (last {float(uplink.get('window_sec', 0.0)):.2f}s):",
        ]
        uplink_bytes = dict(uplink.get("uplink_window_bytes_by_client", {}))
        uplink_mbps = dict(uplink.get("uplink_mbps_by_client", {}))
        uplink_lines = [
            f"    {client_id}: {float(uplink_mbps.get(client_id, 0.0)):.3f}Mbps "
            f"({int(num_bytes)} bytes)"
            for client_id, num_bytes in sorted(uplink_bytes.items())
        ]
        lines.extend(uplink_lines or ["    none"])
        lines.append("  Clients (latest telemetry):")
        client_lines = []
        for client_id, sample in sorted(clients.items()):
            resources = dict(sample.get("resources", {}))
            network = dict(sample.get("network", {}))
            client_lines.append(
                "    "
                f"{client_id}: downlink={float(network.get('downlink_mbps', 0.0)):.3f}Mbps | "
                f"cpu={float(resources.get('cpu_util', 0.0)):.1f}% "
                f"gpu={float(resources.get('gpu_util', 0.0)):.1f}% "
                f"ram={float(resources.get('ram_used_mb', 0.0)):.1f}MB "
                f"vram={float(resources.get('vram_used_mb', 0.0)):.1f}MB"
            )
        lines.extend(client_lines or ["    none"])
        lines.extend([
            "  Average client telemetry (latest window):",
            (
                f"    clients={int(aggregate['client_count'])} "
                f"avg_self_fps={float(aggregate['avg_self_fps']):.2f}"
            ),
            (
                f"    avg_rendering_fps={float(aggregate['avg_rendering_fps']):.2f} "
                f"(streams={int(aggregate['peer_stream_count'])})"
            ),
            (
                f"    expected_renders={int(aggregate['expected_render_count'])} "
                f"rendered={int(aggregate['rendered_frame_count'])} "
                f"drop={float(aggregate['peer_rendering_drop_ratio']):.1%}"
            ),
            (
                f"    avg_e2e={float(aggregate['avg_e2e_ms']):.2f}ms "
                f"(n={int(aggregate['e2e_sample_count'])}) "
                f"avg_psnr={float(aggregate['avg_psnr']):.2f}dB "
                f"(n={int(aggregate['psnr_sample_count'])})"
            ),
        ])
        return "\n".join(lines)


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _weighted_total(
    rows: list[dict[str, Any]],
    value_key: str,
    count_key: str,
) -> tuple[float, int]:
    total = 0.0
    count = 0
    for row in rows:
        row_count = max(0, int(_number(row.get(count_key, 0))))
        total += _number(row.get(value_key, 0.0)) * row_count
        count += row_count
    return total, count


def _record_timestamp_ms(record: dict[str, Any]) -> float:
    telemetry = dict(record.get("telemetry", record))
    return _number(record.get("timestamp_ms", telemetry.get("timestamp_ms", 0.0)))


def _latest_avatar_sync_iterations(records: list[dict[str, Any]]) -> dict[str, int]:
    """Return the iteration carried by each avatar's highest synced version."""
    latest: dict[str, tuple[int, int]] = {}
    for record in records:
        sync = record.get("avatar_sync")
        client_id = str(record.get("client_id", ""))
        if not client_id or not isinstance(sync, dict):
            continue
        version = int(_number(sync.get("version", -1)))
        iteration = int(_number(sync.get("training_iteration", -1)))
        if version < 0 or iteration < 0:
            continue
        if version >= latest.get(client_id, (-1, 0))[0]:
            latest[client_id] = (version, iteration)
    return {client_id: iteration for client_id, (_, iteration) in sorted(latest.items())}


def _format_avatar_sync_iterations(iterations: object) -> str:
    if not isinstance(iterations, dict) or not iterations:
        return ""
    values = " ".join(f"{client_id}={int(iteration)}" for client_id, iteration in iterations.items())
    return f"\n[EdgeResourceMonitor] Avatar synced iterations: {values}"


def _self_frame_count(telemetry: dict[str, Any]) -> int:
    """Read source frames created by the client that emitted this telemetry."""
    self_metrics = telemetry.get("self", {})
    if not isinstance(self_metrics, dict):
        return 0
    return max(0, int(_number(self_metrics.get("generated", 0))))


def _latest_rendering_totals(samples: dict[str, dict[str, Any]]) -> tuple[int, int]:
    """Aggregate expected renders and completed renders for latest windows."""
    client_ids = set(samples)
    source_frames_by_client = {
        client_id: _self_frame_count(sample)
        for client_id, sample in samples.items()
    }
    rendered_by_link: Counter[tuple[str, str]] = Counter()
    for rendering_client_id, sample in samples.items():
        for source_client_id, metrics in dict(sample.get("peer_quality", {})).items():
            if isinstance(metrics, dict):
                rendered_by_link[(str(source_client_id), rendering_client_id)] += max(
                    0,
                    int(_number(metrics.get("rendered_count", 0))),
                )

    expected = 0
    rendered = 0
    for source_client_id in client_ids:
        for rendering_client_id in client_ids - {source_client_id}:
            expected += source_frames_by_client[source_client_id]
            rendered += rendered_by_link[(source_client_id, rendering_client_id)]
    return expected, rendered


def _empty_aggregate() -> dict[str, float | int]:
    return {
        "client_count": 0,
        "expected_render_count": 0,
        "rendered_frame_count": 0,
        "rendering_survival_ratio": 0.0,
        "peer_rendering_drop_ratio": 0.0,
        "avg_self_fps": 0.0,
        "avg_rendering_fps": 0.0,
        "peer_stream_count": 0,
        "avg_e2e_ms": 0.0,
        "e2e_sample_count": 0,
        "avg_psnr": 0.0,
        "psnr_sample_count": 0,
    }
