import os

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


class FrameManager:
    def __init__(self):
        self.frames = []
        self.bg_color = torch.FloatTensor([1.0, 1.0, 1.0])

    def get_frame(self, frame_idx):
        return self.frames[frame_idx]

    def __len__(self):
        return len(self.frames)

    def process_frame(self, frame_idx, frame):
        pass

    def load_from_file(self, seq_name, gt_root, alpha_root, target_num=None):
        alpha_root = os.path.join(alpha_root, 'alphas')

        exts = (".jpg", ".jpeg", ".png")

        image_files = sorted(
            [f for f in os.listdir(gt_root) if f.lower().endswith(exts)],
            key=lambda x: int(os.path.splitext(x)[0])
        )
        num_frames = len(image_files)

        if target_num is not None:
            num_frames = min(target_num, num_frames)

        for idx in tqdm(range(num_frames)):
            gt_path = os.path.join(gt_root, f"{idx}.jpg")
            gt_img = np.array(Image.open(gt_path).convert("RGB"))

            alpha_path = os.path.join(alpha_root, f"{idx:05d}.png")
            alpha = np.array(Image.open(alpha_path).convert("L"))

            gt_img = torch.tensor(gt_img).float().permute(2, 0, 1) / 255.0
            alpha = torch.tensor(alpha).float().unsqueeze(0) / 255.0

            gt_img = gt_img * alpha + self.bg_color.view(3, 1, 1) * (1 - alpha)

            self.frames.append(gt_img)
