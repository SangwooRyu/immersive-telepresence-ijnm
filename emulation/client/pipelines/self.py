"""Input loop for the self pipeline."""

from __future__ import annotations

import threading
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
SubmitPersonalization = Callable[[ExecutionContext, dict[str, Any]], None]
RecordFrameCompleted = Callable[[str], None]
RecordFrameDropped = Callable[[str, str], None]
RecordSourceFrame = Callable[[], None]
SubmitPeerTask = Callable[[dict[str, Any]], None]


@dataclass(frozen=True)
class SelfPipelineConfig:
    """Input and runtime settings for the self pipeline."""

    sequence_root: Path
    fps: float
    session_duration_sec: float
    use_timing_breakdown: bool


@dataclass(frozen=True)
class SelfPipelineServices:
    """Collaborators used to route frames and report terminal outcomes."""

    adaptation_manager: AdaptationManager
    submit_task: SubmitTask
    submit_offloaded_task: SubmitOffloadedTask
    publish_motion: PublishMotion
    submit_personalization: SubmitPersonalization
    record_source_frame: RecordSourceFrame | None = None
    record_frame_completed: RecordFrameCompleted | None = None
    record_frame_dropped: RecordFrameDropped | None = None


@dataclass
class _SelfPipelineState:
    """Mutable state confined to one SelfPipeline instance."""

    pending_lock: threading.Lock = field(default_factory=threading.Lock)
    pending_tasks: int = 0
    idle: threading.Event = field(default_factory=threading.Event)
    frame_records_lock: threading.Lock = field(default_factory=threading.Lock)
    frame_records: dict[int, dict[str, int]] = field(default_factory=dict)
    terminal_frame_indices: set[int] = field(default_factory=set)
    source_images: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        self.idle.set()


class SelfPipeline:
    """Read self-camera frames from the dataset at a fixed frame rate."""

    def __init__(
        self,
        config: SelfPipelineConfig,
        services: SelfPipelineServices,
    ) -> None:
        if config.fps <= 0:
            raise ValueError("self_stream_fps must be greater than zero")
        if config.session_duration_sec <= 0:
            raise ValueError("session_duration_sec must be greater than zero")
        self.config = config
        self.services = services
        self._state = _SelfPipelineState()

    def run(self, stop_event: threading.Event) -> int:
        """Read all available self frames, stopping promptly when requested."""
        images = _iter_self_frames(self.config.sequence_root)
        with self._state.frame_records_lock:
            self._state.frame_records.clear()
            self._state.terminal_frame_indices.clear()
            self._state.source_images = tuple(images)
        frame_interval_sec = 1.0 / self.config.fps
        started_at = time.monotonic()
        deadline = started_at + self.config.session_duration_sec
        frames_read = 0

        for frame_idx, image_path in enumerate(images):
            target_at = started_at + frame_idx * frame_interval_sec
            if target_at >= deadline:
                break
            wait_time = target_at - time.monotonic()
            if wait_time > 0 and stop_event.wait(wait_time):
                break
            if stop_event.is_set() or time.monotonic() >= deadline:
                break

            timestamps = {"created_ms": now_ms()}
            if self.config.use_timing_breakdown:
                timestamps["read_started_ms"] = now_ms()
            image_bytes = image_path.read_bytes()
            if self.config.use_timing_breakdown:
                timestamps["read_finished_ms"] = now_ms()
            frame = {
                "frame_idx": frame_idx,
                "payload": {
                    "image_path": str(image_path),
                    "image_bytes": image_bytes,
                },
                "timestamps": timestamps,
            }
            self._record_frame_timestamps(frame)
            if self.services.record_source_frame is not None:
                self.services.record_source_frame()
            context = self.services.adaptation_manager.current_context("self", frame_idx)
            self._start_frame(context, frame)
            frames_read += 1

        self._wait_until_idle(stop_event, deadline)
        return frames_read

    def _start_frame(
        self,
        context: ExecutionContext,
        frame: dict[str, Any],
    ) -> None:
        """Submit the first local stage for one input frame."""
        if "landmark" not in context.placement.self_pipeline.local_task_names:
            self.services.submit_offloaded_task(context, "landmark", frame)
            self._record_frame_completed(frame)
            return
        self._submit_local_stage(context, "landmark", frame)

    def handle_task_result(self, result: dict[str, Any]) -> None:
        """Advance the self pipeline when a local worker finishes a stage."""
        task = result.get("task")
        if not isinstance(task, dict) or task.get("pipeline_name") != "self":
            return

        context = task.get("execution_context")
        if not isinstance(context, ExecutionContext):
            raise ValueError("self worker result is missing its execution context")

        task_name = str(task.get("task_name", ""))
        frame = _task_frame(task)
        timestamps = dict(frame["timestamps"])
        if self.config.use_timing_breakdown:
            timestamps[f"{task_name}_worker_started_ms"] = int(result["worker_started_ms"])
            timestamps[f"{task_name}_worker_finished_ms"] = int(result["worker_finished_ms"])
            timestamps[f"{task_name}_result_enqueued_ms"] = int(result["worker_result_enqueued_ms"])
            timestamps[f"{task_name}_result_received_ms"] = now_ms()
        if task_name == "motion":
            timestamps["local_completed_ms"] = now_ms()
        frame["timestamps"] = timestamps
        self._record_frame_timestamps(frame)
        try:
            if task_name == "motion":
                motion_output = result.get("result")
                if not isinstance(motion_output, dict):
                    raise ValueError("motion worker result requires an object result")
                _frame_payload(frame)["motion"] = motion_output
                self.services.submit_personalization(context, frame)
                self.services.publish_motion(
                    int(frame["frame_idx"]),
                    motion_output,
                    timestamps,
                )
                return

            if task_name != "landmark":
                return

            landmark_output = result.get("result")
            if not isinstance(landmark_output, dict):
                raise ValueError("landmark worker result requires an object result")
            kpt_original = landmark_output.get("kpt_original")
            if not isinstance(kpt_original, list):
                raise ValueError("landmark worker result requires kpt_original")
            _frame_payload(frame)["kpt_original"] = kpt_original
            if "motion" in context.placement.self_pipeline.local_task_names:
                self._submit_local_stage(context, "motion", frame)
            else:
                self.services.submit_offloaded_task(context, "motion", frame)
                self._record_frame_completed(frame)
        finally:
            self._complete_local_stage()
            if task_name == "motion":
                self._record_frame_completed(frame)

    def _submit_local_stage(
        self,
        context: ExecutionContext,
        task_name: str,
        frame: dict[str, Any],
    ) -> None:
        with self._state.pending_lock:
            self._state.pending_tasks += 1
            self._state.idle.clear()
        try:
            _frame_payload(frame)
            if self.config.use_timing_breakdown:
                frame["timestamps"][f"{task_name}_submitted_ms"] = now_ms()
            self._record_frame_timestamps(frame)
            self.services.submit_task(context, task_name, frame)
        except Exception:
            self._complete_local_stage()
            raise

    def discard_task(self, task: dict[str, Any]) -> None:
        """Mark a queue-replaced task as complete without advancing it."""
        if task.get("pipeline_name") == "self":
            frame = _task_frame(task)
            task_name = str(task.get("task_name", "unknown"))
            if self.config.use_timing_breakdown:
                frame["timestamps"][f"{task_name}_dropped_ms"] = now_ms()
            else:
                frame["timestamps"]["dropped_ms"] = now_ms()
            self._record_frame_timestamps(frame)
            self._record_frame_dropped(frame, f"{task['pipeline_name']}_{task_name}")
            self._complete_local_stage()

    def _complete_local_stage(self) -> None:
        with self._state.pending_lock:
            self._state.pending_tasks -= 1
            if self._state.pending_tasks < 0:
                raise RuntimeError("self pipeline has no pending task to complete")
            if self._state.pending_tasks == 0:
                self._state.idle.set()

    def _wait_until_idle(self, stop_event: threading.Event, deadline: float) -> None:
        while not stop_event.is_set() and time.monotonic() < deadline:
            if self._state.idle.wait(timeout=min(0.05, max(deadline - time.monotonic(), 0.0))):
                return

    def wait_until_idle(self, timeout_sec: float) -> bool:
        """Wait for already submitted frames to reach a terminal state."""
        if timeout_sec < 0:
            raise ValueError("timeout_sec cannot be negative")
        return self._state.idle.wait(timeout=timeout_sec)

    def read_source_image(self, frame_idx: int) -> bytes:
        """Read a source image using the frame paths indexed at pipeline start."""
        with self._state.frame_records_lock:
            images = self._state.source_images
        if frame_idx < 0 or frame_idx >= len(images):
            raise ValueError(f"unknown self frame index: {frame_idx}")
        return images[frame_idx].read_bytes()

    def _record_frame_timestamps(self, frame: dict[str, Any]) -> None:
        with self._state.frame_records_lock:
            self._state.frame_records[int(frame["frame_idx"])] = dict(frame["timestamps"])

    def _record_frame_completed(self, frame: dict[str, Any]) -> None:
        if self._record_terminal_frame(frame) and self.services.record_frame_completed is not None:
            self.services.record_frame_completed("self")

    def _record_frame_dropped(self, frame: dict[str, Any], queue_name: str) -> None:
        if self._record_terminal_frame(frame) and self.services.record_frame_dropped is not None:
            self.services.record_frame_dropped("self", queue_name)

    def _record_terminal_frame(self, frame: dict[str, Any]) -> bool:
        with self._state.frame_records_lock:
            frame_idx = int(frame["frame_idx"])
            if frame_idx in self._state.terminal_frame_indices:
                return False
            self._state.terminal_frame_indices.add(frame_idx)
            return True


def _iter_self_frames(sequence_root: Path) -> list[Path]:
    """Return the old emulation's self input files in playback order."""
    image_root = sequence_root / "ori_imgs"
    if not image_root.exists():
        raise FileNotFoundError(f"self frame image root does not exist: {image_root}")

    images = sorted(
        (
            path
            for path in image_root.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=_image_sort_key,
    )
    if not images:
        raise FileNotFoundError(f"no self frame images found in {image_root}")
    return images


def _image_sort_key(path: Path) -> tuple[int, int | str]:
    try:
        return (0, int(path.stem))
    except ValueError:
        return (1, path.name)


def _task_frame(task: dict[str, Any]) -> dict[str, Any]:
    frame = task.get("frame")
    if not isinstance(frame, dict) or not isinstance(frame.get("timestamps"), dict):
        raise ValueError("task requires a frame with timestamps")
    _frame_payload(frame)
    return frame


def _frame_payload(frame: dict[str, Any]) -> dict[str, Any]:
    payload = frame.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("frame requires an object payload")
    return payload
