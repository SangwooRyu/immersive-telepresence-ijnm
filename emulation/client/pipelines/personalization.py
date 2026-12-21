"""Client-owned wrapper around the shared personalization executor."""

from __future__ import annotations

from typing import Any

from emulation.common.personalization import PersonalizationExecutor
from common.config import AvatarConfig


class PersonalizationPipeline:
    """Expose the shared executor through the Client pipeline boundary."""

    def __init__(
        self,
        client_id: str,
        cfg: AvatarConfig | None = None,
        device: str = "cuda",
    ) -> None:
        self._executor = PersonalizationExecutor(client_id, cfg, device)

    @property
    def stage(self):
        return self._executor.stage

    @property
    def training_iteration(self) -> int:
        return self._executor.training_iteration

    def process(self, frame_idx: int, image_bytes: bytes, motion: dict[str, Any]) -> dict[str, object]:
        return self._executor.process(frame_idx, image_bytes, motion)

    def export_avatar_state(self, include_personalization_state: bool = False) -> bytes:
        return self._executor.export_avatar_state(include_personalization_state)

    def import_personalization_state(self, avatar_state_bytes: bytes) -> None:
        self._executor.import_personalization_state(avatar_state_bytes)

    def deactivate(self) -> None:
        self._executor.deactivate()

    def close(self) -> None:
        self._executor.close()
