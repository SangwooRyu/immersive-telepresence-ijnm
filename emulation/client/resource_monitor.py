"""Minimal runtime metrics for the emulation client."""

from __future__ import annotations

import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

from emulation.common.terminal import TerminalColor
from emulation.common.resources import MachineResourceMonitor, bytes_per_window_to_mbps
from emulation.client.timing import now_ms


class CounterMetrics:
    """Cumulative and interval counters, owned under ResourceMonitor's lock."""

    def __init__(self) -> None:
        self._total: Counter[str] = Counter()
        self._interval: Counter[str] = Counter()

    def increment(self, name: str, count: int = 1) -> None:
        if not name:
            raise ValueError("metric name cannot be empty")
        if count < 0:
            raise ValueError("counter increment cannot be negative")
        self._total[name] += count
        self._interval[name] += count

    def total_snapshot(self) -> dict[str, int]:
        return dict(self._total)

    def consume_interval(self) -> dict[str, int]:
        interval = dict(self._interval)
        self._interval.clear()
        return interval


@dataclass
class PeerQualityWindow:
    """One telemetry window's peer-render quality totals."""

    rendered_count: int = 0
    e2e_sum_ms: float = 0.0
    e2e_count: int = 0
    psnr_sum: float = 0.0
    psnr_count: int = 0

    def add(self, e2e_ms: float | None, psnr: float | None) -> None:
        self.rendered_count += 1
        if e2e_ms is not None:
            self.e2e_sum_ms += float(e2e_ms)
            self.e2e_count += 1
        if psnr is not None:
            self.psnr_sum += float(psnr)
            self.psnr_count += 1

    def consume(self, elapsed_sec: float) -> "PeerQualityAverage":
        average = PeerQualityAverage(
            rendering_fps=self.rendered_count / elapsed_sec,
            rendered_count=self.rendered_count,
            e2e_avg_ms=self.e2e_sum_ms / self.e2e_count if self.e2e_count else 0.0,
            e2e_count=self.e2e_count,
            psnr_avg=self.psnr_sum / self.psnr_count if self.psnr_count else 0.0,
            psnr_count=self.psnr_count,
        )
        self.rendered_count = 0
        self.e2e_sum_ms = 0.0
        self.e2e_count = 0
        self.psnr_sum = 0.0
        self.psnr_count = 0
        return average


@dataclass(frozen=True)
class PeerQualityAverage:
    """Peer quality summary published for the most recent telemetry window."""

    rendering_fps: float = 0.0
    rendered_count: int = 0
    e2e_avg_ms: float = 0.0
    e2e_count: int = 0
    psnr_avg: float = 0.0
    psnr_count: int = 0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "rendering_fps": self.rendering_fps,
            "rendered_count": self.rendered_count,
            "e2e_avg_ms": self.e2e_avg_ms,
            "e2e_count": self.e2e_count,
            "psnr_avg": self.psnr_avg,
            "psnr_count": self.psnr_count,
        }


@dataclass
class PeerQualityState:
    """Mutable peer quality state, grouped to keep monitor ownership compact."""

    window: PeerQualityWindow = field(default_factory=PeerQualityWindow)
    latest: PeerQualityAverage = field(default_factory=PeerQualityAverage)


@dataclass
class TelemetryWindow:
    """Shared time base and frame-input counts for one telemetry window."""

    started_at: float = field(default_factory=time.monotonic)
    self_generated: int = 0
    self_completed: int = 0
    downlink_bytes: int = 0

    def record_self_generated(self) -> None:
        self.self_generated += 1

    def record_self_completed(self) -> None:
        self.self_completed += 1

    def record_downlink_bytes(self, num_bytes: int) -> None:
        self.downlink_bytes += max(0, int(num_bytes))

    def consume(self) -> "TelemetryWindowSummary":
        now = time.monotonic()
        elapsed_sec = max(now - self.started_at, 1e-6)
        completed = self.self_completed
        generated = self.self_generated
        downlink_bytes = self.downlink_bytes
        self.started_at = now
        self.self_completed = 0
        self.self_generated = 0
        self.downlink_bytes = 0
        return TelemetryWindowSummary(
            elapsed_sec=elapsed_sec,
            self_generated=generated,
            self_completed=completed,
            self_fps=completed / elapsed_sec,
            downlink_bytes=downlink_bytes,
            downlink_mbps=bytes_per_window_to_mbps(downlink_bytes, elapsed_sec),
        )


@dataclass(frozen=True)
class TelemetryWindowSummary:
    """Final aggregate values for one completed telemetry window."""

    elapsed_sec: float
    self_generated: int
    self_completed: int
    self_fps: float
    downlink_bytes: int
    downlink_mbps: float


class ResourceMonitor:
    """Periodically aggregate client counters and peer-render quality telemetry."""

    def __init__(
        self,
        log_interval_sec: float,
        telemetry_interval_sec: float = 1.0,
        machine_monitor: MachineResourceMonitor | None = None,
        telemetry_sink: Callable[[dict[str, object]], None] | None = None,
    ) -> None:
        if log_interval_sec <= 0:
            raise ValueError("resource log interval must be greater than zero")
        if telemetry_interval_sec <= 0:
            raise ValueError("client telemetry interval must be greater than zero")
        self.log_interval_sec = log_interval_sec
        self.telemetry_interval_sec = telemetry_interval_sec
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._counters = CounterMetrics()
        self._machine_monitor = machine_monitor or MachineResourceMonitor()
        self._latest_resources: dict[str, float | bool | str | int] = {}
        self._peer_quality: dict[str, PeerQualityState] = {}
        self._telemetry_window = TelemetryWindow()
        self._latest_self_throughput = {"fps": 0.0, "completed": 0}
        self._latest_network = {"downlink_window_bytes": 0, "downlink_mbps": 0.0}
        self._telemetry_sink = telemetry_sink

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._lock:
            # Preload and the Session start barrier are outside the measured window.
            self._telemetry_window.started_at = time.monotonic()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="client-resource-monitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def set_telemetry_sink(self, sink: Callable[[dict[str, object]], None] | None) -> None:
        """Set the transport callback invoked after each telemetry collection."""
        with self._lock:
            self._telemetry_sink = sink

    def record_pipeline_frame_completed(self, pipeline_name: str) -> None:
        with self._lock:
            self._counters.increment(_frame_metric_name(pipeline_name, "processed"))
            if pipeline_name == "self":
                self._telemetry_window.record_self_completed()

    def record_pipeline_frame_dropped(self, pipeline_name: str, queue_name: str) -> None:
        if not queue_name:
            raise ValueError("queue name cannot be empty")
        with self._lock:
            self._counters.increment(_frame_metric_name(pipeline_name, "dropped"))
            self._record_queue_drop(queue_name)

    def record_queue_drop(self, queue_name: str) -> None:
        """Record a dropped item from a named runtime queue."""
        if not queue_name:
            raise ValueError("queue name cannot be empty")
        with self._lock:
            self._record_queue_drop(queue_name)

    def record_downlink_bytes(self, num_bytes: int) -> None:
        """Accumulate bytes received by the client on any gRPC channel."""
        with self._lock:
            self._telemetry_window.record_downlink_bytes(num_bytes)

    def record_peer_render(
        self,
        peer_id: str = "",
        e2e_ms: float | None = None,
        psnr: float | None = None,
    ) -> None:
        """Record a completed peer render and its optional E2E/QC samples."""
        with self._lock:
            self._counters.increment("peer_frames.processed")
            self._peer_quality.setdefault(peer_id or "unknown-peer", PeerQualityState()).window.add(
                e2e_ms,
                psnr,
            )

    def record_peer_frame_received(self) -> None:
        """Record one peer frame accepted by this client's rendering pipeline."""
        with self._lock:
            self._counters.increment("peer_frames.received")

    def record_source_frame(self) -> None:
        """Record one source frame before it enters the self pipeline."""
        with self._lock:
            self._counters.increment("self_frames.generated")
            self._telemetry_window.record_self_generated()

    def record_counter(self, name: str, count: int = 1) -> None:
        """Record a count metric using a stable, dot-separated metric name.

        Future runtime metrics can use their own namespace, for example
        ``workers.landmark.errors`` or ``network.sent_frames``.
        """
        with self._lock:
            self._counters.increment(name, count)

    def snapshot(self) -> dict[str, object]:
        """Return cumulative counters plus a fresh instantaneous resource sample."""
        resources = self._sample_resources()
        with self._lock:
            self._latest_resources = resources
            counters = self._counters.total_snapshot()
            return {
                "self_generated_frames": counters.get("self_frames.generated", 0),
                "self_processed_frames": counters.get("self_frames.processed", 0),
                "self_dropped_frames": counters.get("self_frames.dropped", 0),
                "peer_received_frames": counters.get("peer_frames.received", 0),
                "peer_processed_frames": counters.get("peer_frames.processed", 0),
                "peer_dropped_frames": counters.get("peer_frames.dropped", 0),
                "queue_drops": _queue_drop_view(counters),
                "peer_quality": {
                    peer_id: state.latest.to_dict()
                    for peer_id, state in self._peer_quality.items()
                },
                "throughput": dict(self._latest_self_throughput),
                "network": dict(self._latest_network),
                "resources": dict(self._latest_resources),
                "counters": counters,
            }

    def collect_telemetry(self) -> dict[str, object]:
        """Finalize and clear the current peer-quality telemetry window."""
        resources = self._sample_resources()
        with self._lock:
            self._latest_resources = resources
            window = self._telemetry_window.consume()
            self._latest_self_throughput = {
                "fps": window.self_fps,
                "completed": window.self_completed,
            }
            self._latest_network = {
                "downlink_window_bytes": window.downlink_bytes,
                "downlink_mbps": window.downlink_mbps,
            }
            for state in self._peer_quality.values():
                state.latest = state.window.consume(window.elapsed_sec)
            counters = self._counters.total_snapshot()
            return {
                "timestamp_ms": now_ms(),
                "window_sec": window.elapsed_sec,
                "self": {
                    **self._latest_self_throughput,
                    "generated": window.self_generated,
                },
                "network": dict(self._latest_network),
                "resources": dict(resources),
                # Drop counters are cumulative, like the frame totals in a
                # snapshot.  In particular, peer_rendering.<client_id>
                # identifies the bounded render queue that evicted a frame.
                "self_dropped_frames": counters.get("self_frames.dropped", 0),
                "peer_dropped_frames": counters.get("peer_frames.dropped", 0),
                "peer_received_frames": counters.get("peer_frames.received", 0),
                "queue_drops": _queue_drop_view(counters),
                "peer_quality": {
                    peer_id: state.latest.to_dict()
                    for peer_id, state in self._peer_quality.items()
                },
            }

    def _run(self) -> None:
        next_telemetry_at = time.monotonic() + self.telemetry_interval_sec
        next_log_at = time.monotonic() + self.log_interval_sec
        while not self._stop_event.wait(max(min(next_telemetry_at, next_log_at) - time.monotonic(), 0.0)):
            now = time.monotonic()
            if now >= next_telemetry_at:
                telemetry = self.collect_telemetry()
                # Start the next interval at the actual collection time.
                # A delayed sample/RPC must not trigger millisecond catch-up windows.
                next_telemetry_at = time.monotonic() + self.telemetry_interval_sec
                self._publish_telemetry(telemetry)
            if now >= next_log_at:
                with self._lock:
                    total_counters = self._counters.total_snapshot()
                    quality = {
                        peer_id: state.latest.to_dict()
                        for peer_id, state in self._peer_quality.items()
                    }
                    self_throughput = dict(self._latest_self_throughput)
                    resources = dict(self._latest_resources)
                    network = dict(self._latest_network)
                    self._counters.consume_interval()
                message = self._format_log(
                    total_counters,
                    resources,
                    network,
                    self_throughput,
                    quality,
                )
                print(f"{TerminalColor.CYAN}{message}{TerminalColor.RESET}", flush=True)
                next_log_at += self.log_interval_sec

    def _format_log(
        self,
        total_counters: dict[str, int],
        resources: dict[str, float | bool | str | int],
        network: dict[str, float | int],
        self_throughput: dict[str, float | int],
        peer_quality: dict[str, dict[str, float | int]],
    ) -> str:
        """Format monitor state in stable, scan-friendly groups."""
        queue_drops = _queue_drop_view(total_counters)
        lines = [
            "[ResourceMonitor]",
            (
                "  Frames (total): "
                f"self generated={total_counters.get('self_frames.generated', 0)} "
                f"processed={total_counters.get('self_frames.processed', 0)} "
                f"dropped={total_counters.get('self_frames.dropped', 0)} | "
                f"peer received={total_counters.get('peer_frames.received', 0)} "
                f"processed={total_counters.get('peer_frames.processed', 0)} "
                f"dropped={total_counters.get('peer_frames.dropped', 0)}"
            ),
            (
                f"  Self throughput (latest window): fps={float(self_throughput['fps']):.2f} "
                f"(completed={int(self_throughput['completed'])})"
            ),
            (
                "  Resources (instant): "
                f"cpu={float(resources.get('cpu_util', 0.0)):.1f}% "
                f"gpu={float(resources.get('gpu_util', 0.0)):.1f}% "
                f"ram={float(resources.get('ram_used_mb', 0.0)):.1f}MB "
                f"vram={float(resources.get('vram_used_mb', 0.0)):.1f}MB"
            ),
            (
                "  Network (latest window): "
                f"downlink={float(network['downlink_mbps']):.3f}Mbps "
                f"({int(network['downlink_window_bytes'])} bytes)"
            ),
        ]
        lines.append("  Queue drops (total):")
        queue_lines = [
            f"    {queue_name}: {count}"
            for queue_name, count in sorted(queue_drops.items())
        ]
        lines.extend(queue_lines or ["    none"])
        lines.append(f"  Peer quality (latest {self.telemetry_interval_sec:g}s window):")
        quality_lines = [
            "    "
            f"{peer_id}: rendering_fps={float(metrics['rendering_fps']):.2f} "
            f"(completed={int(metrics['rendered_count'])}), "
            f"e2e={float(metrics['e2e_avg_ms']):.1f}ms "
            f"(n={int(metrics['e2e_count'])}), "
            f"psnr={float(metrics['psnr_avg']):.2f}dB "
            f"(n={int(metrics['psnr_count'])})"
            for peer_id, metrics in sorted(peer_quality.items())
        ]
        lines.extend(quality_lines or ["    none"])
        return "\n".join(lines)

    def _record_queue_drop(self, queue_name: str) -> None:
        self._counters.increment(f"queues.{queue_name}.dropped")

    def _publish_telemetry(self, telemetry: dict[str, object]) -> None:
        with self._lock:
            sink = self._telemetry_sink
        if sink is None:
            return
        try:
            sink(telemetry)
        except Exception as error:
            print(
                f"{TerminalColor.YELLOW}[ResourceMonitor] Telemetry publish failed: {error}"
                f"{TerminalColor.RESET}",
                flush=True,
            )

    def _sample_resources(self) -> dict[str, float | bool | str | int]:
        return self._machine_monitor.snapshot(timestamp_ms=now_ms()).to_dict()


def _queue_drop_view(counters: dict[str, int]) -> dict[str, int]:
    """Extract queue names from ``queues.<name>.dropped`` counters."""
    prefix = "queues."
    suffix = ".dropped"
    return {
        name[len(prefix) : -len(suffix)]: count
        for name, count in counters.items()
        if name.startswith(prefix) and name.endswith(suffix)
    }


def _frame_metric_name(pipeline_name: str, status: str) -> str:
    if not pipeline_name:
        raise ValueError("pipeline name cannot be empty")
    return f"{pipeline_name}_frames.{status}"
