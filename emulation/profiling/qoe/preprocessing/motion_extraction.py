"""Generate offline FLAME and camera parameters for QoE profiling."""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from common.config import load_landmark_detection_config, load_motion_estimation_config
from emulation.core.stages.landmark_detection import LandmarkDetectionStage
from emulation.core.stages.motion_estimation import MotionEstimationStage


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def generate_motion_parameters(image_root: Path, output_root: Path, device: str) -> int:
    """Run emulation landmark and motion stages directly for every source frame."""
    output_root.mkdir(parents=True, exist_ok=True)
    landmark_stage = LandmarkDetectionStage(load_landmark_detection_config(), device=device)
    motion_stage = MotionEstimationStage(load_motion_estimation_config(), device=device)
    image_paths = _image_paths(image_root)

    try:
        for frame_idx, image_path in enumerate(tqdm(image_paths, desc="Motion extraction")):
            frame = {
                "frame_idx": frame_idx,
                "payload": {"image_bytes": image_path.read_bytes()},
            }
            landmarks = landmark_stage.process(frame)
            frame["payload"]["kpt_original"] = landmarks["kpt_original"]
            motion = motion_stage.process(frame)

            with (output_root / f"{frame_idx:05d}.json").open("w", encoding="utf-8") as output:
                json.dump(motion, output, indent=4)
    finally:
        landmark_stage.close()

    return len(image_paths)


def _image_paths(image_root: Path) -> list[Path]:
    return sorted(
        (path for path in image_root.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: int(path.stem),
    )
