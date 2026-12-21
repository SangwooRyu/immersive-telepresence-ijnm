"""Edge executor for one participant's personalization pipeline."""

from __future__ import annotations

from typing import Any

from emulation.common.personalization import PersonalizationExecutor
from common.config import AvatarConfig
from emulation.core.stages.personalization import PersonalizationStage


class EdgePersonalizationPipeline:
    """Own personalization state within one Edge worker process."""

    def __init__(
        self,
        owner_client_id: str,
        cfg: AvatarConfig | None = None,
        device: str = "cuda",
        personalization_stage: PersonalizationStage | None = None,
        training_event_queue: Any | None = None,
    ) -> None:
        self.owner_client_id = owner_client_id
        self._training_event_queue = training_event_queue
        self._executor = PersonalizationExecutor(
            owner_client_id,
            cfg,
            device,
            personalization_stage,
            self._publish_training_completed if training_event_queue is not None else None,
        )
        self.stage.training_ready = False
        self._executor.deactivate()

    @property
    def stage(self) -> PersonalizationStage:
        return self._executor.stage

    @property
    def training_iteration(self) -> int:
        return self._executor.training_iteration

    def run(self, task: dict[str, Any]) -> dict[str, object]:
        """Drop inputs until the owner state has been imported."""
        if task.get("task_name") == "state_import":
            avatar_state_bytes = task.get("avatar_state_bytes")
            if not isinstance(avatar_state_bytes, bytes):
                raise ValueError("personalization state import requires avatar_state_bytes")
            self._executor.import_personalization_state(avatar_state_bytes)
            return {"status": "ready", "training_iteration": self.training_iteration}
        if task.get("task_name") == "deactivate":
            self._executor.deactivate()
            return {"status": "inactive", "training_iteration": self.training_iteration}
        if task.get("task_name") != "update":
            raise ValueError("Edge personalization only accepts update, state_import, or deactivate tasks")
        image_bytes = task.get("image_bytes")
        motion = task.get("motion")
        if not isinstance(image_bytes, bytes) or not isinstance(motion, dict):
            raise ValueError("personalization update requires image_bytes and motion")
        # print(f"Edge {self.owner_client_id}: received {len(image_bytes)} bytes and {len(motion)} items")
        return {
            "frame_idx": int(task.get("frame_idx", -1)),
            "image_size_bytes": len(image_bytes),
            **self._executor.process(int(task.get("frame_idx", -1)), image_bytes, motion),
        }

    def close(self) -> None:
        self._executor.close()

    def export_avatar_state(self, include_personalization_state: bool = False) -> bytes:
        return self._executor.export_avatar_state(include_personalization_state)

    def _publish_training_completed(self, training_iteration: int) -> None:
        """Publish actual training completion to the Edge worker result relay."""
        assert self._training_event_queue is not None
        self._training_event_queue.put(
            {
                "ok": True,
                "task": {
                    "pipeline_name": "personalization",
                    "task_name": "training_completed",
                    "client_id": self.owner_client_id,
                },
                "result": {
                    "client_id": self.owner_client_id,
                    "training_iteration": training_iteration,
                },
            }
        )
