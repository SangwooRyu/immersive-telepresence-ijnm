"""Prepare the offline inputs consumed by QoE-model profiling."""

from __future__ import annotations

import argparse
from pathlib import Path

from common.config import PROJECT_ROOT
from emulation.profiling.qoe.preprocessing.foreground_masking import generate_alpha_masks
from emulation.profiling.qoe.preprocessing.motion_extraction import generate_motion_parameters


PREPROCESSED_ROOT = PROJECT_ROOT / "preprocessed" / "NeRFBlendshape"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare offline QoE profiling inputs.")
    parser.add_argument("--data-root", type=Path, default=Path("NeRFBlendshape/dataset"))
    parser.add_argument("--avatar-id", default="id1")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_root = args.data_root / args.avatar_id / "ori_imgs"
    output_root = PREPROCESSED_ROOT / args.avatar_id

    print("Generating foreground masks...")
    mask_count = generate_alpha_masks(image_root, output_root / "alphas", args.device)
    print(f"Generated {mask_count} foreground masks.")

    print("Extracting motion parameters...")
    motion_count = generate_motion_parameters(image_root, output_root / "params", args.device)
    print(f"Generated {motion_count} motion parameter files.")


if __name__ == "__main__":
    main()
