"""Prepare offline avatar data for QoE-model profiling.

Example::
    conda run -n vv-sim python -m emulation.profiling.qoe.runner --avatar-id id1

"""

from __future__ import annotations

import os
import json
import argparse

from pathlib import Path

from common.config import PROJECT_ROOT, load_avatar_config
from emulation.core.avatar.head_avatar import HeadAvatar
from emulation.core.offline.frame_manager import FrameManager
from emulation.core.offline.motion_manager import MotionManager
from emulation.profiling.qoe.trainer import QoETrainer


QOE_TRAINING_CONFIG = {
    "max_iterations": 10000,
    "iterations_per_update": 1,
    "sliding_window_size": 1,
    "evaluation_window_size": 8,
    "eval_interval": 10,
    "start_iteration": 0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare offline data for QoE-model profiling.")
    parser.add_argument("--data-root", type=Path, default=Path("NeRFBlendshape/dataset"))
    parser.add_argument("--avatar-id", default="id1")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_root = args.data_root / args.avatar_id / "ori_imgs"
    preprocessed_root = PROJECT_ROOT / "preprocessed" / "NeRFBlendshape" / args.avatar_id
    save_root = PROJECT_ROOT / "emulation" / "profiling" / "result" / "qoe"
    os.makedirs(save_root, exist_ok=True)

    print("Loading frames...")
    frame_manager = FrameManager()
    frame_manager.load_from_file(args.avatar_id, gt_root=image_root, alpha_root=preprocessed_root)
    print(f"Loaded {len(frame_manager)} frames.")

    print("Loading motions...")
    motion_manager = MotionManager(device=args.device)
    motion_manager.load_from_file(data_root=preprocessed_root)
    print(f"Loaded {len(motion_manager)} motion records.")

    print("Loading head avatar...")
    avatar = HeadAvatar(
        load_avatar_config(),
        device=args.device,
        mode="personalization",
        peer_id=args.avatar_id,
    )
    trainer = QoETrainer(
        avatar,
        args.avatar_id,
        frame_manager,
        motion_manager,
        QOE_TRAINING_CONFIG,
    )

    profile = trainer.train_online(setup_training=True, verbose=True)

    with open(f'{save_root}/qoe_{args.avatar_id}.json', "w") as f:
        json.dump(profile, f, indent=4)



if __name__ == "__main__":
    main()
