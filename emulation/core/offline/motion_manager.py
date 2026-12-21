import json
from pathlib import Path

import torch
from tqdm import tqdm


class MotionManager:
    def __init__(self, device='cuda'):
        self.device = device
        self.data_len = 0
        self.cached_data = {}

        self.bg_color = torch.FloatTensor([[1.0, 1.0, 1.0]]).to(self.device)

    def get_motion(self, frame_idx):
        motion = self.cached_data.get(frame_idx, None)
        return motion

    def has_motion(self, frame_idx):
        return frame_idx in self.cached_data

    def get_valid_frame_indices(self, num_frames=None):
        indices = sorted(self.cached_data.keys())
        if num_frames is not None:
            indices = [idx for idx in indices if idx < num_frames]
        return indices

    def __len__(self):
        return self.data_len

    def load_from_file(self, data_root, target_num=None):
        motion_dict = {}

        param_dir = Path(data_root) / 'params'
        param_files = sorted(
            [
                path for path in param_dir.iterdir()
                if path.suffix.lower() == '.json' and path.stem.isdigit()
            ],
            key=lambda path: int(path.stem)
        )

        if target_num is not None:
            param_files = param_files[:target_num]

        for param_filepath in tqdm(param_files):
            frame_idx = int(param_filepath.stem)
            with open(param_filepath, "r") as param_json:
                params = json.load(param_json)

            motion = self.preprocess_params(frame_idx, params)
            motion_dict[frame_idx] = motion

        self.data_len = len(motion_dict)
        self.cached_data = motion_dict

    def preprocess_params(self, frame_idx, params):
        # Process FLAME Param
        flame_param = {}
        flame_param['betas'] = torch.FloatTensor(params['flame_param']['shape']).view(1, -1)
        flame_param['expr'] = torch.FloatTensor(params['flame_param']['expr']).view(1, -1)

        flame_param['global_orient'] = torch.FloatTensor(params['flame_param']['root_pose']).view(1, -1)
        flame_param['jaw_pose'] = torch.FloatTensor(params['flame_param']['jaw_pose']).view(1, -1)
        flame_param['neck_pose'] = torch.FloatTensor(params['flame_param']['neck_pose']).view(1, -1)
        flame_param['eye_pose'] = torch.FloatTensor(params['flame_param']['leye_pose'] + params['flame_param']['reye_pose']).view(1, -1)
        flame_param['trans'] = torch.FloatTensor([0.0, 0.0, 0.0]).view(1, -1)

        # Process Camera Param
        K = torch.eye(3)
        K[0, 0] = params['camera_param']['focal'][0]
        K[1, 1] = params['camera_param']['focal'][1]
        K[0, 2] = params['camera_param']['princpt'][0]
        K[1, 2] = params['camera_param']['princpt'][1]
        K = K.float().unsqueeze(0)

        cam_param = {}
        cam_param['w2c'] = torch.FloatTensor(params['camera_param']['extrinsic_w2c']).unsqueeze(0)
        cam_param['intr'] = K

        motion = {}
        motion['frame_idx'] = frame_idx
        motion['flame'] = flame_param
        motion['cam'] = cam_param

        return motion

    def to_device(self, motion, device):
        out = {}

        for k, v in motion.items():
            if isinstance(v, dict):
                out[k] = {
                    kk: vv.to(device) if torch.is_tensor(vv) else vv
                    for kk, vv in v.items()
                }
            elif torch.is_tensor(v):
                out[k] = v.to(device)
            else:
                out[k] = v

        return out
