"""Generate offline foreground alpha masks for QoE profiling."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from tqdm import tqdm

from common.config import load_personalization_config


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def generate_alpha_masks(image_root: Path, output_root: Path, device: str) -> int:
    """Write one RVM foreground alpha mask for every source image.

    The RVM model configuration is shared with the emulation personalization
    stage. This is intentionally an offline operation: it retains RVM's
    recurrent state across the source sequence and writes the resulting masks.
    """
    import torch
    import torchvision
    from libs.rvm.model import MattingNetwork

    config = load_personalization_config()
    output_root.mkdir(parents=True, exist_ok=True)

    matting = MattingNetwork(variant=config.matting_variant).eval().to(device)
    matting.load_state_dict(
        torch.load(str(config.matting_ckpt), map_location=device, weights_only=True)
    )

    recurrent_states = [None] * 4
    image_paths = _image_paths(image_root)
    with torch.inference_mode():
        for frame_idx, image_path in enumerate(tqdm(image_paths, desc="Foreground masking")):
            rgb = torchvision.io.read_image(str(image_path))[:3].unsqueeze(0).unsqueeze(0)
            rgb = rgb.to(device=device, dtype=torch.float32).div_(255.0)
            _, alpha, *recurrent_states = matting(
                rgb,
                *recurrent_states,
                downsample_ratio=1.0,
            )
            mask = (alpha[0, 0] * 255).to("cpu", dtype=torch.uint8).numpy()[0]
            Image.fromarray(mask).save(output_root / f"{frame_idx:05d}.png")

    return len(image_paths)


def _image_paths(image_root: Path) -> list[Path]:
    return sorted(
        (path for path in image_root.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: int(path.stem),
    )
