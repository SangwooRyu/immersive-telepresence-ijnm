"""Edge executor for one participant's peer-rendering pipeline."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any

from emulation.core.stages.rendering import RenderingStage


DEBUG_OUTPUT_ROOT = Path(__file__).resolve().parents[3] / "tmp" / "edge_peer"


SubmitPeerTask = Callable[[str, dict[str, object]], None]


@dataclass
class _PeerSchedulerState:
    """One owner worker's bounded peer lanes and active rendering task."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    pending_by_rendering_client: dict[str, deque[dict[str, object]]] = field(
        default_factory=dict
    )
    rendering_client_order: deque[str] = field(default_factory=deque)
    active_rendering_client_id: str = ""


class EdgePeerScheduler:
    """Schedule one owner's peer rendering fairly before its worker inbox."""

    def __init__(
        self,
        owner_client_id: str,
        queue_maxsize: int,
        submit_task: SubmitPeerTask,
    ) -> None:
        if queue_maxsize <= 0:
            raise ValueError("edge peer queue maxsize must be greater than zero")
        self.owner_client_id = owner_client_id
        self._queue_maxsize = queue_maxsize
        self._submit_task = submit_task
        self._state = _PeerSchedulerState()

    def submit_motion(self, task: dict[str, object]) -> None:
        """Keep the newest motion per rendered client and schedule if idle."""
        rendering_client_id = str(task["rendering_client_id"])
        with self._state.lock:
            pending = self._state.pending_by_rendering_client.setdefault(
                rendering_client_id,
                deque(),
            )
            if len(pending) >= self._queue_maxsize:
                pending.popleft()
            pending.append(task)
            if rendering_client_id not in self._state.rendering_client_order:
                self._state.rendering_client_order.append(rendering_client_id)
        self._schedule_next()

    def handle_worker_result(self, worker_result: dict[str, object]) -> None:
        """Release the active lane after its rendering task has completed."""
        task = worker_result.get("task")
        if (
            not isinstance(task, dict)
            or task.get("pipeline_name") != "peer"
            or task.get("task_name") != "rendering"
            or task.get("owner_client_id") != self.owner_client_id
        ):
            return
        rendering_client_id = str(task["rendering_client_id"])
        with self._state.lock:
            if self._state.active_rendering_client_id != rendering_client_id:
                return
            self._state.active_rendering_client_id = ""
        self._schedule_next()

    def _schedule_next(self) -> None:
        with self._state.lock:
            if self._state.active_rendering_client_id:
                return
            while self._state.rendering_client_order:
                rendering_client_id = self._state.rendering_client_order.popleft()
                pending = self._state.pending_by_rendering_client[rendering_client_id]
                task = pending.popleft()
                if pending:
                    self._state.rendering_client_order.append(rendering_client_id)
                else:
                    del self._state.pending_by_rendering_client[rendering_client_id]
                self._state.active_rendering_client_id = rendering_client_id
                break
            else:
                return
        try:
            self._submit_task(self.owner_client_id, task)
        except Exception:
            with self._state.lock:
                self._state.active_rendering_client_id = ""
            self._schedule_next()
            raise


class EdgePeerSchedulers:
    """Own the independent rendering schedulers for all Edge worker owners."""

    def __init__(
        self,
        owner_client_ids: Iterable[str],
        queue_maxsize: int,
        submit_task: SubmitPeerTask,
    ) -> None:
        self._schedulers = {
            owner_client_id: EdgePeerScheduler(
                owner_client_id,
                queue_maxsize,
                submit_task,
            )
            for owner_client_id in owner_client_ids
        }

    def submit_motion(self, task: dict[str, object]) -> None:
        self._scheduler(str(task["owner_client_id"])).submit_motion(task)

    def handle_worker_result(self, worker_result: dict[str, object]) -> None:
        task = worker_result.get("task")
        if not isinstance(task, dict) or task.get("pipeline_name") != "peer":
            return
        owner_client_id = task.get("owner_client_id")
        if isinstance(owner_client_id, str):
            self._scheduler(owner_client_id).handle_worker_result(worker_result)

    def _scheduler(self, owner_client_id: str) -> EdgePeerScheduler:
        try:
            return self._schedulers[owner_client_id]
        except KeyError as error:
            raise ValueError(f"unknown Edge peer worker owner: {owner_client_id!r}") from error


class EdgePeerPipeline:
    """Own peer avatar state and rendering within one Edge worker process."""

    def __init__(
        self,
        owner_client_id: str,
        data_root: str,
        rendering_stage: RenderingStage | None = None,
    ) -> None:
        self.owner_client_id = owner_client_id
        self._rendering_stage = rendering_stage or RenderingStage(data_root=data_root)

    def run(self, task: dict[str, Any]) -> dict[str, Any]:
        """Render the client avatar selected by the Session motion relay."""
        if task["task_name"] == "avatar_load":
            return self._load_avatar(task)
        rendering_client_id = task["rendering_client_id"]
        frame_idx = task["frame_idx"]
        avatar_id = task["avatar_id"]
        motion = task["motion"]
        quality_source = self._rendering_stage.prefetch_quality_source(frame_idx, avatar_id)
        # print(f"Edge rendering owner: {self.owner_client_id}, target: {rendering_client_id}")
        result = {
            "rendering_client_id": rendering_client_id,
            "session_id": task["session_id"],
            "frame_idx": frame_idx,
            "avatar_id": avatar_id,
            "motion": motion,
            "rendering": self._rendering_stage.process(
                frame_idx,
                rendering_client_id,
                avatar_id,
                motion,
                quality_source_future=quality_source,
            ),
            "timestamps": task["timestamps"],
        }
        # Profiling uses the real worker/pipeline path but must not turn every
        # measured rendering iteration into a debug-image write.
        if bool(task.get("save_debug_output", True)):
            _save_stage_result(task, result)
        return result

    def _load_avatar(self, task: dict[str, Any]) -> dict[str, Any]:
        rendering_client_id = task["rendering_client_id"]
        avatar_version = task["avatar_version"]
        loaded = self._rendering_stage.load_avatar_state(
            rendering_client_id,
            task["avatar_state_bytes"],
            avatar_version,
        )
        if not loaded:
            return {
                "rendering_client_id": rendering_client_id,
                "avatar_version": avatar_version,
                "avatar_load_request_id": task["avatar_load_request_id"],
                "status": "skipped_stale",
            }
        return {
            "rendering_client_id": rendering_client_id,
            "avatar_version": avatar_version,
            "avatar_load_request_id": task["avatar_load_request_id"],
            "status": "loaded",
        }

    def close(self) -> None:
        """Release resources owned by the rendering stage."""
        self._rendering_stage.close()


def _save_stage_result(task: dict[str, Any], result: dict[str, Any]) -> None:
    """Persist temporary Edge peer rendering output for flow validation."""
    rendering = result["rendering"]
    render_bytes = rendering.get("render_bytes")
    if not isinstance(render_bytes, bytes):
        return
    owner_client_id = str(task["owner_client_id"])
    rendering_client_id = str(result["rendering_client_id"])
    frame_idx = int(result["frame_idx"])
    output_dir = DEBUG_OUTPUT_ROOT / owner_client_id / rendering_client_id
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{frame_idx:06d}.jpg").write_bytes(render_bytes)
