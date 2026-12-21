

"""Motion-estimation stage shared by Client and Edge runtimes."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image

from common.config import MotionEstimationConfig, load_motion_estimation_config


class MotionEstimationStage:
    def __init__(
        self,
        cfg: MotionEstimationConfig | None = None,
        device: str = "cuda",
    ) -> None:
        # import heavy libraries here to load in worker process
        import cv2
        import torch

        from libs.deca.decalib.deca import DECA
        from emulation.core.avatar.flame import FLAME
        from emulation.core.utils.lmk_utils import project_landmarks

        # To use in other method
        self.cv2 = cv2
        self.torch = torch
        self.project_landmarks = project_landmarks
        
        self.cfg = cfg or load_motion_estimation_config()
        self.device = device

        self.flame_model = FLAME(self.cfg.flame).to(device)
        self.deca = DECA(config=self.cfg.deca.to_deca_config(), device=device)

        self.focal = [2000, 2000]
        self.princpt = [256, 256]
        self.K = np.array(
            [[self.focal[0], 0, self.princpt[0]], [0, self.focal[1], self.princpt[1]], [0, 0, 1]]
        )
        self.width = int(self.princpt[0] * 2)
        self.height = int(self.princpt[1] * 2)
        self._projection_focal = torch.tensor([self.focal], dtype=torch.float32)
        self._projection_princpt = torch.tensor([self.princpt], dtype=torch.float32)
        self.landmark_indices = np.arange(17, 68)
        self._previous_extrinsic = None
        self.warmup()

    def warmup(self) -> None:
        """Run the GPU inference path before this worker accepts real frames.

        Camera estimation depends on real two-dimensional landmarks, so it is
        intentionally excluded: warmup must not create a dummy camera that can
        become the fallback for a later frame.
        """
        dummy_image = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        for _ in range(self.cfg.warmup_iterations):
            input_image = self._prepare_input_image(dummy_image)
            root_pose, jaw_pose, shape, expr = self._estimate_flame_parameters(input_image)
            self._flame_landmarks(root_pose, jaw_pose, shape, expr)

    def process(self, frame: dict[str, Any]) -> dict[str, Any]:
        """Estimate camera and FLAME parameters from one landmarked frame."""
        image, kpt_original = _decode_motion_input(frame)
        input_image = self._prepare_input_image(image)
        root_pose, jaw_pose, shape, expr = self._estimate_flame_parameters(input_image)
        model_landmarks = self._flame_landmarks(root_pose, jaw_pose, shape, expr)
        extrinsic = self._estimate_camera(model_landmarks, kpt_original)

        return {
            "camera_param": self._camera_result(extrinsic),
            "flame_param": {
                "root_pose": root_pose.detach().cpu().tolist(),
                "jaw_pose": jaw_pose.detach().cpu().tolist(),
                "neck_pose": [0.0, 0.0, 0.0],
                "leye_pose": [0.0, 0.0, 0.0],
                "reye_pose": [0.0, 0.0, 0.0],
                "shape": shape.squeeze(0).detach().cpu().tolist(),
                "expr": expr.squeeze(0).detach().cpu().tolist(),
            },
        }

    def _prepare_input_image(self, image: np.ndarray):
        image_tensor = self.torch.from_numpy(
            np.ascontiguousarray(image)
        ).permute(2, 0, 1).unsqueeze(0)
        image_tensor = image_tensor.to(self.device).float() / 255.0
        return self.torch.nn.functional.interpolate(
            image_tensor,
            size=(224, 224),
            mode="bilinear",
            align_corners=True,
        )

    def _estimate_flame_parameters(self, input_image):
        with self.torch.inference_mode():
            codedict = self.deca.encode(input_image)
            self.deca.decode(
                codedict,
                rendering=False,
                return_vis=False,
                use_detail=False,
                vis_lmk=False,
            )
            root_pose = codedict["pose"][:, :3].view(3)
            jaw_pose = codedict["pose"][:, 3:].view(3)
            shape = codedict["shape"].view(-1).unsqueeze(0)
            expr = codedict["exp"].view(-1).unsqueeze(0)
        return root_pose, jaw_pose, shape, expr

    def _flame_landmarks(self, root_pose, jaw_pose, shape, expr):
        zero_pose = self.torch.zeros(1, 3, device=self.device)
        pose = self.torch.cat([root_pose, jaw_pose], dim=0).unsqueeze(0)
        eye_pose = self.torch.zeros(1, 6, device=self.device)
        with self.torch.inference_mode():
            _, _, landmarks3d = self.flame_model.forward(
                shape_params=shape,
                expression_params=expr,
                pose_params=pose,
                neck_pose=zero_pose,
                eye_pose=eye_pose,
                transl=zero_pose,
                move_by_root_joint=False,
            )
        return landmarks3d[0].detach().cpu().numpy().astype(np.float32)

    def _estimate_camera(self, model_landmarks: np.ndarray, kpt_original: np.ndarray) -> np.ndarray:
        image_landmarks = kpt_original[:, :2].astype(np.float32).copy()
        image_landmarks[:, 0] *= self.width
        image_landmarks[:, 1] *= self.height

        success, rvec, tvec = self.cv2.solvePnP(
            model_landmarks[self.landmark_indices],
            image_landmarks[self.landmark_indices],
            self.K.astype(np.float32),
            None,
            flags=self.cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            if self._previous_extrinsic is None:
                raise RuntimeError("solvePnP failed and no previous camera parameters are available")
            return self._previous_extrinsic

        extrinsic = self._extrinsic_matrix(rvec, tvec)
        if not self.cfg.use_camera_check or self._is_valid_camera(
            model_landmarks,
            rvec,
            tvec,
            kpt_original,
        ):
            self._previous_extrinsic = extrinsic
            return extrinsic
        if self._previous_extrinsic is not None:
            return self._previous_extrinsic
        raise RuntimeError("invalid camera parameters and no previous parameters are available")

    def _extrinsic_matrix(self, rvec, tvec) -> np.ndarray:
        rotation_cv, _ = self.cv2.Rodrigues(rvec)
        extrinsic = np.identity(4)
        extrinsic[:3, :3] = rotation_cv
        extrinsic[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)
        return extrinsic

    def _is_valid_camera(
        self,
        model_landmarks: np.ndarray,
        rvec: np.ndarray,
        tvec: np.ndarray,
        kpt_original: np.ndarray,
    ) -> bool:
        projection_rotation, projection_translation = self._projection_camera(rvec, tvec)
        projected = self.project_landmarks(
            self.torch.from_numpy(model_landmarks).unsqueeze(0),
            self.torch.from_numpy(projection_rotation).unsqueeze(0),
            self.torch.from_numpy(projection_translation).unsqueeze(0),
            self._projection_focal,
            self._projection_princpt,
            (self.height, self.width),
        )
        projected = projected.squeeze(0).numpy()
        target = kpt_original[:, :2]
        indices = self.landmark_indices
        projected_normalized = projected.copy()
        projected_normalized[:, 0] /= self.width
        projected_normalized[:, 1] /= self.height
        reprojection_loss = np.mean(
            (projected_normalized[indices] - target[indices]) ** 2
        )

        projected_used = projected[indices]
        inside_image = (
            (projected_used[..., 0] >= 0)
            & (projected_used[..., 0] < self.width)
            & (projected_used[..., 1] >= 0)
            & (projected_used[..., 1] < self.height)
        )
        visible_ratio = np.mean(inside_image)
        camera_landmarks = (
            model_landmarks @ projection_rotation + projection_translation.reshape(1, 3)
        )
        min_depth = np.min(camera_landmarks[indices, 2])
        return bool(
            reprojection_loss < 1e-2
            and visible_ratio > 0.8
            and min_depth > 1e-2
        )

    def _projection_camera(self, rvec, tvec) -> tuple[np.ndarray, np.ndarray]:
        """Convert OpenCV parameters for the internal projection helper."""
        rotation_cv, _ = self.cv2.Rodrigues(rvec)
        axis_flip = np.diag([-1.0, -1.0, 1.0])
        rotation = rotation_cv.T @ axis_flip
        translation = axis_flip @ np.asarray(tvec, dtype=np.float32).reshape(3)
        return rotation.astype(np.float32), translation.astype(np.float32)

    def _camera_result(self, extrinsic: np.ndarray) -> dict[str, object]:
        return {
            "extrinsic_w2c": extrinsic.tolist(),
            "princpt": self.princpt,
            "focal": self.focal,
        }


def _decode_motion_input(frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Decode image bytes and validate landmarks from a pipeline frame."""
    frame_idx = frame.get("frame_idx")
    payload = frame.get("payload")
    if not isinstance(frame_idx, int) or not isinstance(payload, dict):
        raise ValueError("motion stage requires a frame with frame_idx and payload")
    image_bytes = payload.get("image_bytes")
    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise ValueError("motion frame requires non-empty image_bytes")
    kpt_original = np.asarray(payload.get("kpt_original"), dtype=np.float32)
    if kpt_original.ndim != 2 or kpt_original.shape[0] < 68 or kpt_original.shape[1] < 2:
        raise ValueError("motion frame requires at least 68 two-dimensional landmarks")
    with Image.open(io.BytesIO(image_bytes)) as source:
        image = np.asarray(source.convert("RGB"), dtype=np.uint8).copy()
    return image, kpt_original
