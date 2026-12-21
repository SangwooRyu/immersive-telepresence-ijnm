"""Rendering stage shared by Client and Edge runtimes."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from common.config import AvatarConfig, load_avatar_config


class RenderingStage:
    """Base stage for head-avatar rendering."""

    def __init__(
        self,
        cfg: AvatarConfig | None = None,
        device: str = "cuda",
        data_root: str = "",
    ) -> None:
        import cv2
        import torch
        import torch.nn.functional as F
        from emulation.core.avatar.head_avatar import HeadAvatar
        from emulation.core.utils.motion_utils import preprocess_motion_params

        self.cfg = cfg or load_avatar_config()
        self.device = device
        self.data_root = Path(data_root)
        self.jpeg_quality = self.cfg.rendering.jpeg_quality
        self.use_qc = self.cfg.rendering.use_qc
        self._loaded_avatar_versions: dict[str, int] = {}

        self.cv2 = cv2
        self.torch = torch
        self.F = F
        self.preprocess_motion_params = preprocess_motion_params
        if self.use_qc:
            from torchmetrics.functional.image import peak_signal_noise_ratio
            from torchvision.io import ImageReadMode, read_image

            self.peak_signal_noise_ratio = peak_signal_noise_ratio
            self.ImageReadMode = ImageReadMode
            self.read_image = read_image
            self._quality_source_loader = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="quality-source-loader",
            )

        self.avatar = HeadAvatar(self.cfg, self.device, mode="rendering")
        self.warmup()

    def warmup(self) -> None:
        """Exercise deform and Gaussian rendering before real avatar states arrive."""
        if self.cfg.rendering.warmup_iterations == 0:
            return

        warmup_peer_id = "__rendering_warmup__"
        self.avatar.init_gs(warmup_peer_id)
        try:
            params = self._warmup_params()
            with self.torch.inference_mode():
                for _ in range(self.cfg.rendering.warmup_iterations):
                    gs = self.avatar.deform(warmup_peer_id, params)
                    self.avatar.render_gaussians(warmup_peer_id, params, gs)
        finally:
            del self.avatar.peer_states[warmup_peer_id]

    def _warmup_params(self) -> dict[str, dict[str, Any]]:
        """Create a canonical pose and camera without depending on a peer state."""
        w2c = self.torch.eye(4, dtype=self.torch.float32, device=self.device)
        w2c[2, 3] = 1.2
        intrinsic = self.torch.tensor(
            [[2000.0, 0.0, 256.0], [0.0, 2000.0, 256.0], [0.0, 0.0, 1.0]],
            dtype=self.torch.float32,
            device=self.device,
        )
        return {
            "flame": self.avatar.get_zero_params(),
            "cam": {
                "w2c": w2c.unsqueeze(0),
                "intr": intrinsic.unsqueeze(0),
            },
        }

    def process(
        self,
        frame_idx,
        client_id,
        avatar_id,
        motion,
        quality_source_future: Future[Any] | None = None,
    ):
        """Render one peer motion frame using the state selected by client ID."""
        with self.torch.inference_mode():
            params = self.preprocess_motion_params(frame_idx, motion, self.device)
            gs = self.avatar.deform(client_id, params)
            out = self.avatar.render_gaussians(client_id, params, gs)

            qc_psnr = None
            if self.use_qc:
                source_image = (
                    quality_source_future.result() if quality_source_future is not None else None
                )
                qc_psnr = self._compute_psnr(
                    out["rgb"],
                    self.data_root / avatar_id / "alpha_masked_imgs" / f"{frame_idx:05d}.png",
                    source_image=source_image,
                    source_was_prefetched=quality_source_future is not None,
                )

        image_bgr = (
            out["rgb"].clamp(0, 1).mul(255).byte().permute(1, 2, 0)[..., [2, 1, 0]]
            .cpu()
            .numpy()
        )

        _, encoded = self.cv2.imencode(
            ".jpg",
            image_bgr,
            [self.cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )
        bytes_encoded = encoded.tobytes()

        return {
            "frame_idx": frame_idx,
            "client_id": client_id,
            "avatar_id": avatar_id,
            "render_bytes": bytes_encoded,
            "qc_psnr": qc_psnr,
        }

    def load_avatar_state(
        self,
        client_id: str,
        avatar_state_bytes: bytes,
        avatar_version: int | None = None,
    ) -> bool:
        """Install a peer snapshot unless its version is already applied or stale."""
        if avatar_version is not None:
            loaded_version = self._loaded_avatar_versions.get(client_id, -1)
            if avatar_version <= loaded_version:
                return False
        self.avatar.import_peer_state(client_id, avatar_state_bytes)
        if avatar_version is not None:
            self._loaded_avatar_versions[client_id] = avatar_version
        return True

    def prefetch_quality_source(self, frame_idx: int, avatar_id: str) -> Future[Any] | None:
        """Begin reading a QC source image while the current frame renders on the GPU."""
        if not self.use_qc:
            return None
        source_image_path = self._quality_source_path(frame_idx, avatar_id)
        return self._quality_source_loader.submit(self._read_quality_source, source_image_path)

    def close(self) -> None:
        """Stop the CPU quality-source loader before the rendering worker exits."""
        if self.use_qc:
            self._quality_source_loader.shutdown(wait=True, cancel_futures=True)

    def _compute_psnr(
        self,
        rendered,
        source_image_path: Path,
        source_image=None,
        source_was_prefetched: bool = False,
    ):
        if source_was_prefetched:
            source = source_image
        else:
            source = self._read_quality_source(source_image_path)
        if source is None:
            return None

        with self.torch.inference_mode():
            ground_truth = source.unsqueeze(0).to(rendered.device)
            ground_truth = ground_truth.to(dtype=self.torch.float32)
            ground_truth.div_(255.0)

            prediction = rendered.detach().unsqueeze(0) if rendered.ndim == 3 else rendered.detach()

            if prediction.shape[-2:] != ground_truth.shape[-2:]:
                ground_truth = self.F.interpolate(
                    ground_truth,
                    size=prediction.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )

            return float(
                self.peak_signal_noise_ratio(prediction, ground_truth, data_range=1.0).item()
            )

    def _quality_source_path(self, frame_idx: int, avatar_id: str) -> Path:
        return self.data_root / avatar_id / "alpha_masked_imgs" / f"{frame_idx:05d}.png"

    def _read_quality_source(self, source_image_path: Path):
        if not source_image_path.is_file():
            return None
        return self.read_image(str(source_image_path), mode=self.ImageReadMode.RGB)
