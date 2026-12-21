"""Personalization stage shared by Client and Edge runtimes."""

from __future__ import annotations
from typing import Any

from common.config import AvatarConfig, load_avatar_config


class PersonalizationStage:
    """Own the trainable head-avatar state for one avatar identity.

    Avatar synchronization belongs outside this stage: its runtime can export
    this stage's avatar state and hand the serialized payload to the session.
    """

    def __init__(
        self,
        client_id: str,
        cfg: AvatarConfig | None = None,
        device: str = "cuda",
    ) -> None:
        import torch
        from torchvision.io import ImageReadMode, decode_image
        from libs.rvm.model import MattingNetwork
        from emulation.core.avatar.head_avatar import HeadAvatar
        from emulation.core.utils.motion_utils import preprocess_motion_params

        self.torch = torch
        self.ImageReadMode = ImageReadMode
        self.decode_image = decode_image
        self.preprocess_motion_params = preprocess_motion_params

        self.cfg = cfg or load_avatar_config()
        self.device = device
        self.client_id = client_id

        self.avatar = HeadAvatar(self.cfg, self.device, mode="personalization", peer_id=client_id)

        self.matting = MattingNetwork(variant=self.cfg.personalization.matting_variant).eval().to(device)
        self.matting.load_state_dict(
            torch.load(
                str(self.cfg.personalization.matting_ckpt),
                map_location=device,
                weights_only=True,
            )
        )
        self.matting_rec_states = [None] * 4
        self.matting_downsample_ratio = 1.0
        self.warmup()

        self.training_ready = hasattr(self.avatar, "optimizer") and hasattr(self.avatar, "deform_optimizer")
        self.training_iteration = 0

    def warmup(self) -> None:
        """Run dummy RVM inference without retaining recurrent state."""
        if self.cfg.personalization.warmup_iterations == 0:
            return
        dummy = self.torch.zeros((1, 1, 3, 512, 512), device=self.device)
        rec_states = [None] * 4
        with self.torch.inference_mode():
            for _ in range(self.cfg.personalization.warmup_iterations):
                _, _, *rec_states = self.matting(
                    dummy,
                    *rec_states,
                    downsample_ratio=self.matting_downsample_ratio,
                )
        self.matting_rec_states = [None] * 4

    def export_avatar_state(self, include_personalization_state: bool = False) -> bytes:
        """Export weights, optionally including the personalization iteration."""
        if include_personalization_state:
            return self.avatar.export_personalization_state(
                self.client_id, self.training_iteration
            )
        # Peer renderers need weights and Gaussian state, not optimizer state.
        return self.avatar.export_peer_state(self.client_id)

    def import_personalization_state(self, avatar_state_bytes: bytes) -> None:
        """Restore weights and iteration, and initialize fresh optimizers."""
        self.training_iteration = self.avatar.import_personalization_state(
            self.client_id,
            avatar_state_bytes,
        )
        self.training_ready = True

    def prepare_input(self, frame_idx: int, image_bytes: bytes, motion: dict[str, Any]):
        """Build one GPU-ready target and render-parameter pair."""
        return (
            self._masked_frame_tensor(image_bytes),
            self.preprocess_motion_params(frame_idx, motion, self.device),
        )

    def train_window(
        self,
        frames: tuple[Any, ...],
        motions: tuple[dict[str, Any], ...],
    ) -> dict[str, int]:
        """Train on one immutable window snapshot without blocking the producer."""
        from emulation.core.utils.loss_utils import huber_loss

        iterations_per_update = self.cfg.personalization.iterations_per_update
        if not self.training_ready:
            self.avatar.training_setup(self.client_id)
            self.training_ready = True

        for _ in range(iterations_per_update):
            loss_all = 0.0

            for frame, motion in zip(frames, motions):
                out = self.avatar.render(self.client_id, motion)
                loss_all = loss_all + huber_loss(out["rgb"], frame, 0.1)

            loss_all = loss_all / len(frames)
            loss_all.backward()

            with self.torch.no_grad():
                self.avatar.optimizer.step()
                self.avatar.deform_optimizer.step()
                self.avatar.optimizer.zero_grad(set_to_none=True)
                self.avatar.deform_optimizer.zero_grad(set_to_none=True)
            self.training_iteration += 1

        return {
            "training_iteration": self.training_iteration,
        }

    def _masked_frame_tensor(self, image_bytes: bytes):
        encoded = self.torch.frombuffer(bytearray(image_bytes), dtype=self.torch.uint8)
        rgb = self.decode_image(encoded, mode=self.ImageReadMode.RGB)
        rgb = rgb.to(self.device)
        rgb = rgb.to(dtype=self.torch.float32)
        rgb.div_(255.0)
        with self.torch.inference_mode():
            _, alpha, *self.matting_rec_states = self.matting(
                rgb.unsqueeze(0).unsqueeze(0),
                *self.matting_rec_states,
                downsample_ratio=self.matting_downsample_ratio,
            )
        background = self.torch.ones((3, 1, 1), device=self.device)
        return (rgb * alpha[0, 0] + background * (1 - alpha[0, 0])).detach()
