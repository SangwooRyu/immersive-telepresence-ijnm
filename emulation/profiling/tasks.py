"""Synchronous profiling handlers for stages that are asynchronous at runtime."""

from __future__ import annotations

from collections import deque
from typing import Any

from emulation.core.stages.personalization import PersonalizationStage


_PERSONALIZATION_STAGE: PersonalizationStage | None = None
_FRAMES: deque[Any] | None = None
_MOTIONS: deque[dict[str, Any]] | None = None


def preload_personalization_stage(payload: dict[str, Any]) -> None:
    """Load the real stage, without the runtime executor's background threads."""
    client_id = str(payload.get("client_id", ""))
    if not client_id:
        raise ValueError("personalization preload requires a client_id")
    _personalization_stage(client_id)


def run_personalization_task(task: dict[str, Any]) -> dict[str, object]:
    """Prepare and train one update synchronously for meaningful task timing."""
    client_id = str(task.get("client_id", ""))
    task_name = str(task.get("task_name", "update"))
    if task_name == "avatar_export":
        stage = _personalization_stage(client_id)
        return {
            "avatar_state_bytes": stage.export_avatar_state(
                bool(task.get("include_personalization_state", False))
            ),
            "training_iteration": stage.training_iteration,
        }
    if task_name != "update":
        raise ValueError(f"unsupported personalization profiling task: {task_name!r}")
    image_bytes = task.get("image_bytes")
    motion = task.get("motion")
    if not client_id or not isinstance(image_bytes, bytes) or not isinstance(motion, dict):
        raise ValueError("personalization update requires client_id, image_bytes, and motion")

    stage = _personalization_stage(client_id)
    frame, prepared_motion = stage.prepare_input(int(task.get("frame_idx", -1)), image_bytes, motion)
    assert _FRAMES is not None and _MOTIONS is not None
    _FRAMES.append(frame)
    _MOTIONS.append(prepared_motion)
    if len(_FRAMES) < _FRAMES.maxlen:
        return {"training_iteration": stage.training_iteration}
    return stage.train_window(tuple(_FRAMES), tuple(_MOTIONS))


def close_worker_resources() -> None:
    global _FRAMES, _MOTIONS, _PERSONALIZATION_STAGE
    _FRAMES = None
    _MOTIONS = None
    _PERSONALIZATION_STAGE = None


def _personalization_stage(client_id: str) -> PersonalizationStage:
    global _FRAMES, _MOTIONS, _PERSONALIZATION_STAGE
    if _PERSONALIZATION_STAGE is None:
        _PERSONALIZATION_STAGE = PersonalizationStage(client_id)
        window_size = _PERSONALIZATION_STAGE.cfg.personalization.window_size
        _FRAMES = deque(maxlen=window_size)
        _MOTIONS = deque(maxlen=window_size)
    elif _PERSONALIZATION_STAGE.client_id != client_id:
        raise ValueError("personalization worker already belongs to another client")
    return _PERSONALIZATION_STAGE
