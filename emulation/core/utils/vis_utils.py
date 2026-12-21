
import cv2
import numpy as np

def output_2_cv2(gs_out):  # (3, H, W) or  (1, H, W)
    frame = gs_out.clamp(0, 1)
    img = (frame*255.).permute(1,2,0).detach().cpu().numpy().astype(np.uint8)
    if frame.shape[0] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img