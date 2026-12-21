
"""Landmark detection stage shared by Client and Edge runtimes."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image

from common.config import LandmarkDetectionConfig, load_landmark_detection_config
from emulation.core.utils.mp2dlib import convert_landmarks_mediapipe_to_dlib


class LandmarkDetectionStage:
    def __init__(
        self,
        cfg: LandmarkDetectionConfig | None = None,
        device: str = "cuda",
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        self.mp = mp

        self.cfg = cfg or load_landmark_detection_config()
        self.device = device

        self.use_105_lmks = self.cfg.use_105_lmks
        self.target_model = self.cfg.lmk_model
        if self.target_model == "mediapipe":
            base_options = python.BaseOptions(
                model_asset_path=str(self.cfg.mp_model_path),
                delegate=python.BaseOptions.Delegate.GPU,
            )
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
                num_faces=1,
            )
            self.face_detector = vision.FaceLandmarker.create_from_options(options)

            lmk_embeddings = np.load(
                self.cfg.static_landmark_embedding_path_mp,
                allow_pickle=True,
                encoding="latin1",
            )
            self.lmk_indices = lmk_embeddings["landmark_indices"]
        self.warmup()

    def warmup(self) -> None:
        """Run configured dummy inferences before accepting real frames."""
        dummy_image = np.zeros((512, 512, 3), dtype=np.uint8)
        for _ in range(self.cfg.warmup_iterations):
            self.get_landmarks(dummy_image)

    def process(self, frame: dict[str, Any]) -> dict[str, Any]:
        """Detect landmarks and return a transport-safe landmark result."""
        decoded_frame = _decode_frame(frame)
        image = decoded_frame["image"]
        landmarks = self.get_landmarks(decoded_frame["rgb_np"])
        if landmarks is None:
            kpt_original = np.zeros((68, 3), dtype=np.float32)
        else:
            kpt_original, _ = landmarks

        return {
            "kpt_original": np.asarray(kpt_original, dtype=np.float32).astype(float).tolist(),
            "image_size": [image.width, image.height],
        }

    def get_landmarks(self, img):
        if self.target_model == "mediapipe":
            image_mp = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=img)
            detection_result = self.face_detector.detect(image_mp)

            if len(detection_result.face_landmarks) > 0:
                if self.use_105_lmks:
                    lmks = self.get_105_landmarks(detection_result.face_landmarks[0])
                else:
                    lmks = self.get_68_landmarks(detection_result.face_landmarks[0])

                kpt = np.asarray(
                    lmks,
                    dtype=np.float32
                )

                # left = np.min(kpt[:, 0])
                # right = np.max(kpt[:, 0])
                # top = np.min(kpt[:, 1])
                # bottom = np.max(kpt[:, 1])

                # bbox = [left, top, right, bottom]

                num_lmks = kpt.shape[0]
                kpt = np.concatenate(
                    [kpt, np.ones((num_lmks, 1), dtype=np.float32)],
                    axis=1
                )

                return kpt, f"kpt{num_lmks}"
            else:
                return None

    def close(self) -> None:
        """Release the MediaPipe task before Python interpreter shutdown.

        ``FaceLandmarker.__del__`` calls into MediaPipe's dispatcher.  Leaving
        that work to interpreter teardown can run after the dispatcher module
        has been cleared, producing a harmless but noisy ``NoneType`` error.
        """
        face_detector = getattr(self, "face_detector", None)
        self.face_detector = None
        if face_detector is not None:
            face_detector.close()

    def get_105_landmarks(self, lmks):
        selected = [[lmks[i].x, lmks[i].y, lmks[i].z] for i in self.lmk_indices]
        return selected

    def get_68_landmarks(self, mp_lmks):
        lmks_np = np.array(list(map(lambda l: np.array([l.x, l.y, l.z]), mp_lmks)))
        lmks_68 = convert_landmarks_mediapipe_to_dlib(lmks_np)
        return lmks_68


def _decode_frame(frame: dict[str, Any]) -> dict[str, Any]:
    """Decode the image data carried by a pipeline frame."""
    frame_idx = frame.get("frame_idx")
    if not isinstance(frame_idx, int):
        raise ValueError("landmark frame requires an integer frame_idx")
    payload = frame.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("landmark frame requires an object payload")

    image = _image_from_payload(payload)
    return {
        "image": image,
        "rgb_np": np.asarray(image, dtype=np.uint8).copy(),
        "frame_idx": frame_idx,
    }


def _image_from_payload(payload: dict[str, Any]) -> Image.Image:
    """Decode the image bytes produced by ``SelfPipeline.run``."""
    image_bytes = payload.get("image_bytes")
    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise ValueError("landmark frame requires non-empty image_bytes")
    with Image.open(io.BytesIO(image_bytes)) as source:
        return source.convert("RGB")
