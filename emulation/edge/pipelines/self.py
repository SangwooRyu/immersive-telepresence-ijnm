"""Edge executor for one participant's self pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from emulation.core.stages.landmark_detection import LandmarkDetectionStage
from emulation.core.stages.motion_estimation import MotionEstimationStage


DEBUG_OUTPUT_ROOT = Path(__file__).resolve().parents[3] / "tmp" / "edge_self"


@dataclass
class _SelfStages:
    """The two reusable stages owned together by one Edge self worker."""

    landmark: LandmarkDetectionStage
    motion: MotionEstimationStage


class EdgeSelfPipeline:
    """Own landmark and motion execution within one Edge worker process."""

    def __init__(
        self,
        owner_client_id: str,
        landmark_stage: LandmarkDetectionStage | None = None,
        motion_stage: MotionEstimationStage | None = None,
    ) -> None:
        self.owner_client_id = owner_client_id
        self._stages = _SelfStages(
            landmark=landmark_stage or LandmarkDetectionStage(),
            motion=motion_stage or MotionEstimationStage(),
        )

    def run(self, task: dict[str, Any]) -> dict[str, Any]:
        """Route one Edge self task to its already-loaded stage."""
        frame = task.get("frame")
        if not isinstance(frame, dict):
            raise ValueError("Edge self task requires an object frame")
        if task.get("task_name") == "landmark":  # landmark + motion offload
            return self._run_landmark_motion(task, frame)
        if task.get("task_name") == "motion":  # motion offload
            motion = self._stages.motion.process(frame)
            # _save_stage_result(task, frame, "motion", motion)
            return motion
        raise ValueError(f"unsupported Edge self task: {task.get('task_name')!r}")

    def _run_landmark_motion(self, task: dict[str, Any], frame: dict[str, Any]) -> dict[str, Any]:
        landmark = self._stages.landmark.process(frame)
        # _save_stage_result(task, frame, "landmark", landmark)
        if "motion" not in task.get("edge_task_names", ()):
            return landmark

        kpt_original = landmark.get("kpt_original")
        if not isinstance(kpt_original, list):
            raise ValueError("Edge landmark result requires kpt_original for motion")
        payload = frame.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("Edge self frame requires an object payload")
        payload["kpt_original"] = kpt_original
        motion = self._stages.motion.process(frame)
        # _save_stage_result(task, frame, "motion", motion)
        return {
            "landmark": landmark,
            "motion": motion,
        }

    def close(self) -> None:
        """Release resources owned by the reusable self pipeline."""
        self._stages.landmark.close()

# For debug
def _save_stage_result(
    task: dict[str, Any],
    frame: dict[str, Any],
    stage_name: str,
    result: dict[str, Any],
) -> None:
    """Persist temporary stage outputs while validating the Edge self flow."""
    client_id = str(task.get("client_id", "unknown-client"))
    frame_idx = frame.get("frame_idx", "unknown-frame")
    output_dir = DEBUG_OUTPUT_ROOT / client_id / stage_name
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{frame_idx}.json").write_text(
        json.dumps(result, ensure_ascii=False),
        encoding="utf-8",
    )
