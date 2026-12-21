"""Motion-parameter conversion shared by avatar stages."""

import torch


def preprocess_motion_params(frame_idx, params, device):
    """Convert transport-safe motion parameters into avatar render tensors."""
    flame_src = params["flame_param"]
    cam_src = params["camera_param"]

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float32, device=device).reshape(1, -1)

    flame_param = {
        "betas": tensor(flame_src["shape"]),
        "expr": tensor(flame_src["expr"]),
        "global_orient": tensor(flame_src["root_pose"]),
        "jaw_pose": tensor(flame_src["jaw_pose"]),
        "neck_pose": tensor(flame_src["neck_pose"]),
        "eye_pose": tensor(flame_src["leye_pose"] + flame_src["reye_pose"]),
        "trans": torch.zeros((1, 3), dtype=torch.float32, device=device),
    }

    focal = cam_src["focal"]
    princpt = cam_src["princpt"]
    cam_param = {
        "w2c": tensor(cam_src["extrinsic_w2c"]).reshape(1, 4, 4),
        "intr": torch.tensor(
            [[focal[0], 0.0, princpt[0]], [0.0, focal[1], princpt[1]], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0),
    }

    return {
        "frame_idx": frame_idx,
        "flame": flame_param,
        "cam": cam_param,
    }
