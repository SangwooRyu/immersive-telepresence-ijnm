"""Stage handlers executed inside client worker processes."""

from __future__ import annotations

from typing import Any

from emulation.core.stages.landmark_detection import LandmarkDetectionStage
from emulation.core.stages.motion_estimation import MotionEstimationStage
from emulation.client.pipelines.personalization import PersonalizationPipeline
from emulation.core.stages.rendering import RenderingStage


_LANDMARK_STAGE: LandmarkDetectionStage | None = None
_MOTION_STAGE: MotionEstimationStage | None = None
_RENDERING_STAGE: RenderingStage | None = None
_PERSONALIZATION_PIPELINE: PersonalizationPipeline | None = None


def close_worker_resources() -> None:
    """Release worker-owned background pipelines before process exit."""
    global _LANDMARK_STAGE, _PERSONALIZATION_PIPELINE, _RENDERING_STAGE
    if _LANDMARK_STAGE is not None:
        _LANDMARK_STAGE.close()
        _LANDMARK_STAGE = None
    if _PERSONALIZATION_PIPELINE is not None:
        _PERSONALIZATION_PIPELINE.close()
        _PERSONALIZATION_PIPELINE = None
    if _RENDERING_STAGE is not None:
        _RENDERING_STAGE.close()
        _RENDERING_STAGE = None


def preload_landmark_stage() -> None:
    """Construct the landmark stage before this worker accepts frames."""
    _landmark_stage()


def preload_motion_stage() -> None:
    """Construct the motion stage before this worker accepts frames."""
    _motion_stage()


def preload_rendering_stage(payload: dict[str, Any]) -> None:
    """Construct the peer rendering stage before avatar delivery starts."""
    _rendering_stage(str(payload.get("data_root", "")))


def preload_personalization_stage(payload: dict[str, Any]) -> None:
    """Construct this client's personalization stage before initial sync."""
    client_id = str(payload.get("client_id", ""))
    if not client_id:
        raise ValueError("personalization preload requires a client_id")
    _personalization_pipeline(client_id)


def run_landmark_task(task: dict[str, Any]) -> dict[str, Any]:
    """Run landmark detection with the worker's reusable stage instance."""
    return _landmark_stage().process(_frame_from_task(task))


def run_motion_task(task: dict[str, Any]) -> dict[str, Any]:
    """Run motion estimation with the worker's reusable stage instance."""
    frame = _frame_from_task(task)
    return _motion_stage().process(frame)


def run_peer_task(task: dict[str, Any]) -> dict[str, Any]:
    """Render peer motion forwarded by Session in the peer worker process."""
    task_name = task.get("task_name")
    if task_name == "avatar_load":
        client_id = str(task.get("source_client_id", ""))
        avatar_state_bytes = task.get("avatar_state_bytes")
        if not client_id or not isinstance(avatar_state_bytes, bytes):
            raise ValueError("peer avatar load requires client_id and avatar_state_bytes")
        loaded = _rendering_stage().load_avatar_state(
            client_id,
            avatar_state_bytes,
            task.get("avatar_version"),
        )
        return {"client_id": client_id, "status": "avatar_loaded" if loaded else "avatar_skipped_stale"}
    if task_name != "rendering":
        raise ValueError("peer worker only accepts rendering tasks")
    message = task.get("message")
    if not isinstance(message, dict):
        raise ValueError("peer motion task requires a message")
    payload = message.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("peer motion message requires an object payload")
    motion = payload.get("motion")
    if not isinstance(motion, dict):
        raise ValueError("peer motion message requires an object motion")

    client_id = str(message.get("sender_id", ""))
    frame_idx = payload.get("frame_idx")
    avatar_id = payload.get("avatar_id", "")
    rendering_stage = _rendering_stage()
    quality_source_future = rendering_stage.prefetch_quality_source(frame_idx, avatar_id)

    return {
        "sender_id": client_id,
        "session_id": str(message.get("session_id", "")),
        "frame_idx": frame_idx,
        "avatar_id": avatar_id,
        "motion": motion,
        "rendering": rendering_stage.process(
            frame_idx,
            client_id,
            avatar_id,
            motion,
            quality_source_future=quality_source_future,
        ),
        "timestamps": payload.get("timestamps", {}),
    }


def run_personalization_task(task: dict[str, Any]) -> dict[str, Any]:
    """Run personalization work in its persistent worker process."""
    task_name = task.get("task_name")
    if task_name not in {"avatar_export", "avatar_status", "deactivate", "state_import", "update"}:
        raise ValueError(f"unsupported personalization task: {task.get('task_name', '')!r}")
    client_id = str(task.get("client_id", ""))
    if not client_id:
        raise ValueError("avatar export requires a client_id")
    pipeline = _personalization_pipeline(client_id)
    if task_name == "update":
        image_bytes = task.get("image_bytes")
        motion = task.get("motion")
        if not isinstance(image_bytes, bytes) or not isinstance(motion, dict):
            raise ValueError("personalization update requires image_bytes and motion")
        return pipeline.process(int(task.get("frame_idx", -1)), image_bytes, motion)
    if task_name == "avatar_status":
        return {"client_id": client_id, "training_iteration": pipeline.training_iteration}
    if task_name == "state_import":
        pipeline.import_personalization_state(task["avatar_state_bytes"])
        return {"client_id": client_id, "training_iteration": pipeline.training_iteration}
    if task_name == "deactivate":
        pipeline.deactivate()
        return {"client_id": client_id, "training_iteration": pipeline.training_iteration}
    return {
        "client_id": client_id,
        "avatar_state_bytes": pipeline.export_avatar_state(
            bool(task.get("include_personalization_state", False))
        ),
        "training_iteration": pipeline.training_iteration,
    }


def _frame_from_task(task: dict[str, Any]) -> dict[str, Any]:
    frame = task.get("frame")
    if not isinstance(frame, dict):
        raise ValueError("task requires a frame")
    if not isinstance(frame.get("frame_idx"), int):
        raise ValueError("frame requires an integer frame_idx")
    payload = frame.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("frame requires an object payload")
    if not isinstance(payload.get("image_path"), str):
        raise ValueError("frame requires an image_path")
    if not isinstance(payload.get("image_bytes"), bytes):
        raise ValueError("frame requires image_bytes")
    return frame


def _landmark_stage() -> LandmarkDetectionStage:
    global _LANDMARK_STAGE
    if _LANDMARK_STAGE is None:
        _LANDMARK_STAGE = LandmarkDetectionStage()
    return _LANDMARK_STAGE


def _motion_stage() -> MotionEstimationStage:
    global _MOTION_STAGE
    if _MOTION_STAGE is None:
        _MOTION_STAGE = MotionEstimationStage()
    return _MOTION_STAGE


def _rendering_stage(data_root: str = "") -> RenderingStage:
    global _RENDERING_STAGE
    if _RENDERING_STAGE is None:
        _RENDERING_STAGE = RenderingStage(data_root=data_root)
    return _RENDERING_STAGE


def _personalization_pipeline(client_id: str) -> PersonalizationPipeline:
    global _PERSONALIZATION_PIPELINE
    if _PERSONALIZATION_PIPELINE is None:
        _PERSONALIZATION_PIPELINE = PersonalizationPipeline(client_id)
    elif _PERSONALIZATION_PIPELINE.stage.client_id != client_id:
        raise ValueError("personalization worker already belongs to another client")
    return _PERSONALIZATION_PIPELINE
