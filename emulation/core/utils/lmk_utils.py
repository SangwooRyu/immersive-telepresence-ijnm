
import os
import torch
import numpy as np
import matplotlib.pyplot as plt


os.environ["PYOPENGL_PLATFORM"] = "egl"

def visualize_landmarks(
    image,          # (H,W,3) uint8 or float
    kpt_2d,         # (N,2)
    save_path=None
):
    img = image.copy()

    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8)

    plt.figure(figsize=(6,6))
    plt.imshow(img)
    plt.scatter(
        kpt_2d[:, 0],
        kpt_2d[:, 1],
        s=10,
        c="lime"
    )
    plt.axis("off")

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)

def project_landmarks(
    landmarks,
    R,
    T,
    focal,
    princpt,
    image_size
):
    """
    Perspective projection without PyTorch3D.

    Args:
        landmarks : (B, N, 3)
        R         : (B, 3, 3)
        T         : (B, 3)
        focal     : (B, 2)  [fx, fy]
        princpt   : (B, 2)  [cx, cy]

    Returns:
        landmarks2d : (B, N, 2)
    """

    # Match PyTorch3D axis convention (same as previous implementation)
    landmarks = landmarks.clone()
    # landmarks[..., 0] *= -1
    # landmarks[..., 1] *= -1

    # World -> Camera
    # X_cam = torch.bmm(landmarks, R.transpose(1, 2))
    X_cam = torch.bmm(landmarks, R)
    X_cam = X_cam + T[:, None, :]

    # Perspective projection
    z = X_cam[..., 2:3].clamp(min=1e-6)

    fx = focal[:, 0].view(-1, 1, 1)
    fy = focal[:, 1].view(-1, 1, 1)

    cx = princpt[:, 0].view(-1, 1, 1)
    cy = princpt[:, 1].view(-1, 1, 1)

    u = fx * X_cam[..., 0:1] / z + cx
    v = fy * X_cam[..., 1:2] / z + cy

    u = image_size[1] - u      # width
    v = image_size[0] - v      # height

    landmarks2d = torch.cat((u, v), dim=-1)

    return landmarks2d

def project_landmarks_p3d(
    landmarks,
    R,
    T,
    focal,
    princpt,
    image_size,
):
    """
    Args:
        landmarks: (B, N, 3) FLAME landmarks (world coordinates)
        R: (B, 3, 3)
        T: (B, 3)
        focal: (B, 2)
        princpt: (B, 2)
        image_size: (H, W)

    Returns:
        landmarks2d: (B, N, 2) pixel coordinates
    """

    from pytorch3d.renderer import PerspectiveCameras

    landmarks = torch.stack(
        (-landmarks[..., 0],
         -landmarks[..., 1],
          landmarks[..., 2]),
        dim=-1
    )

    B = landmarks.shape[0]

    cameras = PerspectiveCameras(
        R=R,
        T=T,
        focal_length=focal,
        principal_point=princpt,
        image_size=torch.tensor(
            [[image_size[0], image_size[1]]],
            device=landmarks.device,
        ).expand(B, -1),
        in_ndc=False,
        device=landmarks.device,
    )

    landmarks2d = cameras.transform_points_screen(landmarks)[..., :2]

    return landmarks2d
