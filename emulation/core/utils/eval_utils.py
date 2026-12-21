
import os

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def save_psnr_ssim_lpips_plot(psnr_list, ssim_list, lpips_list, save_dir="eval_results"):
    sns.set_theme(style="whitegrid")

    # 1x3 서브플롯 생성
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # PSNR 분포 (일반적으로 20~50 사이의 값을 가짐)
    sns.histplot(psnr_list, kde=True, ax=axes[0], color='skyblue')
    axes[0].set_title('PSNR Distribution')
    axes[0].set_xlabel('Value (dB)')
    axes[0].set_ylabel('Frequency')

    # SSIM 분포 (0~1 사이, 1에 가까울수록 좋음)
    sns.histplot(ssim_list, kde=True, ax=axes[1], color='salmon')
    axes[1].set_title('SSIM Distribution')
    axes[1].set_xlabel('Value')
    axes[1].set_ylabel('Frequency')

    # LPIPS 분포 (0~1 사이, 0에 가까울수록 지각적 유사도가 높음)
    sns.histplot(lpips_list, kde=True, ax=axes[2], color='olive')
    axes[2].set_title('LPIPS Distribution')
    axes[2].set_xlabel('Value')
    axes[2].set_ylabel('Frequency')

    plt.tight_layout()
    plt.savefig(f'{save_dir}/metric_distributions.png')

def save_metric_bar_dense_plot(psnr_list, ssim_list, lpips_list, save_dir="eval_results"):
    os.makedirs(save_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    frame_idx = list(range(len(psnr_list)))

    fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True)

    # PSNR
    axes[0].plot(frame_idx, psnr_list, linewidth=1)
    axes[0].set_title('PSNR vs Frame Index')
    axes[0].set_ylabel('PSNR (dB)')

    # SSIM
    axes[1].plot(frame_idx, ssim_list, linewidth=1)
    axes[1].set_title('SSIM vs Frame Index')
    axes[1].set_ylabel('SSIM')

    # LPIPS
    axes[2].plot(frame_idx, lpips_list, linewidth=1)
    axes[2].set_title('LPIPS vs Frame Index')
    axes[2].set_ylabel('LPIPS')
    axes[2].set_xlabel('Frame Index')

    plt.tight_layout()
    plt.savefig(f'{save_dir}/metric_vs_frame.png')

def save_error_map_plot(img_gt, img_pred, time_s, psnr, ssim, lpips, save_dir="eval_results"):
    """
    Args:
        img_gt (np.array): (H, W, 3), uint8, RGB 
        img_pred (np.array): (H, W, 3), uint8, RGB
        time_s (int)
        psnr (float)
        ssim (float)
        lpips (float)
        save_dir (str)
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    diff = np.abs(img_gt.astype(np.float32) - img_pred.astype(np.float32))
    error_map = diff.mean(axis=-1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # [Left] Ground Truth
    axes[0].imshow(img_gt)
    axes[0].set_title(f"Ground Truth ({time_s}s)", fontsize=12)
    axes[0].axis('off')

    # [Center] Prediction
    axes[1].imshow(img_pred)
    axes[1].set_title(f"Prediction (PSNR: {psnr:.2f}dB)", fontsize=12)
    axes[1].axis('off')

    im = axes[2].imshow(error_map, cmap='jet', vmin=0, vmax=50)
    axes[2].set_title(f"Error Map (SSIM: {ssim:.4f}, LPIPS: {lpips:.4f})", fontsize=12)
    axes[2].axis('off')

    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    save_path = os.path.join(save_dir, f"result_{time_s:03d}s.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    return save_path


