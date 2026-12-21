"""Input loop for the self pipeline."""

from __future__ import annotations

import threading
import time
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from emulation.client.adaptation_manager import AdaptationManager, ExecutionContext
from emulation.client.timing import now_ms
from emulation.common import StreamMessage


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SubmitTask = Callable[[ExecutionContext, str, dict[str, Any]], None]
SubmitOffloadedTask = Callable[[ExecutionContext, str, dict[str, Any]], None]
PublishMotion = Callable[[int, dict[str, Any], dict[str, int]], None]
SubmitPersonalization = Callable[[dict[str, Any]], None]
RecordFrameCompleted = Callable[[str], None]
RecordFrameDropped = Callable[[str, str], None]
RecordPeerFrameReceived = Callable[[], None]
SubmitPeerTask = Callable[[dict[str, Any]], None]

@dataclass(frozen=True)
class PeerPipelineServices:
    """Collaborators used to execute peer rendering serially."""

    submit_task: SubmitPeerTask
    record_frame_received: RecordPeerFrameReceived | None = None
    record_frame_dropped: RecordFrameDropped | None = None


@dataclass
class _PeerPipelineState:
    """Bounded pending motion queues per source client and one active task."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    pending_by_client: dict[str, deque[dict[str, Any]]] = field(default_factory=dict)
    client_order: list[str] = field(default_factory=list)
    active_client_id: str = ""
    received_count: int = 0
    dropped_count: int = 0
    completed_count: int = 0


class PeerPipeline:
    """Schedule bounded per-client motion queues onto one rendering worker.

    The single ``client-peer-worker`` renders one client at a time. The worker
    inbox is intentionally unbounded; all peer backpressure and dropping is
    handled in the source-client queue before a task reaches that inbox.
    """

    def __init__(self, queue_maxsize: int, services: PeerPipelineServices) -> None:
        if queue_maxsize <= 0:
            raise ValueError("peer queue maxsize must be greater than zero")
        self.queue_maxsize = queue_maxsize
        self.services = services
        self._state = _PeerPipelineState()

    def submit_motion(self, message: StreamMessage) -> None:
        """Enqueue motion for its source client and schedule work if idle."""
        client_id = message.sender_id
        motion = message.payload.get("motion")
        if not isinstance(motion, dict):
            raise ValueError("peer motion message requires an object motion")

        task = {
            "pipeline_name": "peer",
            "task_name": "rendering",
            "source_client_id": client_id,
            "message": message.to_dict(),
        }
        # print(f"Local rendering target: {client_id}")
        dropped = False
        with self._state.lock:
            self._state.received_count += 1
            pending = self._state.pending_by_client.setdefault(client_id, deque())
            if len(pending) >= self.queue_maxsize:
                pending.popleft()
                self._state.dropped_count += 1
                dropped = True
            pending.append(task)
            if client_id not in self._state.client_order:
                self._state.client_order.append(client_id)
        if dropped and self.services.record_frame_dropped is not None:
            self.services.record_frame_dropped("peer", f"peer_rendering.{client_id}")
        if self.services.record_frame_received is not None:
            self.services.record_frame_received()
        self._schedule_next()

    def handle_task_result(self, result: dict[str, Any]) -> None:
        """Release the active worker slot and submit the next pending client."""
        task = result.get("task")
        if (
            not isinstance(task, dict)
            or task.get("pipeline_name") != "peer"
            or task.get("task_name") != "rendering"
        ):
            return
        client_id = str(task.get("source_client_id", ""))
        with self._state.lock:
            if client_id != self._state.active_client_id:
                return
            self._state.active_client_id = ""
            self._state.completed_count += 1
        self._schedule_next()

    def status(self) -> dict[str, object]:
        """Return scheduler state for diagnostics."""
        with self._state.lock:
            return {
                "active_client_id": self._state.active_client_id,
                "pending_client_ids": list(self._state.client_order),
                "pending_count": sum(len(pending) for pending in self._state.pending_by_client.values()),
                "pending_by_client": {
                    client_id: len(pending)
                    for client_id, pending in self._state.pending_by_client.items()
                },
                "received_count": self._state.received_count,
                "dropped_count": self._state.dropped_count,
                "completed_count": self._state.completed_count,
            }

    def wait_until_idle(self, timeout_sec: float) -> bool:
        """Wait for all scheduled peer render tasks to complete."""
        if timeout_sec < 0:
            raise ValueError("timeout_sec cannot be negative")
        deadline = time.monotonic() + timeout_sec
        while True:
            status = self.status()
            if not status["active_client_id"] and not status["pending_count"]:
                return True
            remaining_sec = deadline - time.monotonic()
            if remaining_sec <= 0:
                return False
            time.sleep(min(0.01, remaining_sec))

    def _schedule_next(self) -> None:
        with self._state.lock:
            if self._state.active_client_id:
                return
            task = None
            while self._state.client_order:
                client_id = self._state.client_order.pop(0)
                pending = self._state.pending_by_client.get(client_id)
                if pending:
                    task = pending.popleft()
                    if pending:
                        self._state.client_order.append(client_id)
                    else:
                        del self._state.pending_by_client[client_id]
                    self._state.active_client_id = client_id
                    break
            if task is None:
                return

        try:
            self.services.submit_task(task)
        except Exception:
            with self._state.lock:
                if self._state.active_client_id == task["source_client_id"]:
                    self._state.active_client_id = ""
            self._schedule_next()
            raise
