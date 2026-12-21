#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp

import time
import numpy as np


# def huber_loss(network_output, gt, alpha=0.1):
#     diff = torch.abs(network_output - gt)
#     mask = (diff < alpha).float()
#     loss = 0.5*diff**2*mask + alpha*(diff-0.5*alpha)*(1.-mask)
#     return loss.mean()

def huber_loss(network_output, gt, alpha=0.1, weights=None):
    diff = torch.abs(network_output - gt)
    mask = (diff < alpha).float()
    loss = 0.5 * diff**2 * mask + alpha * (diff - 0.5 * alpha) * (1. - mask)

    if weights is None:
        return loss.mean()

    per_sample_loss = loss.flatten(1).mean(dim=1)
    return (per_sample_loss * weights).mean()

def l1_loss(network_output, gt, weights=None):
    abs_diff = torch.abs(network_output - gt)

    if weights is None:
        return abs_diff.mean()
    
    per_sample_loss = abs_diff.flatten(1).mean(dim=1)
    return (per_sample_loss * weights).mean()

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


def masked_psnr(img_gt, img_pred, alpha_mask, data_range=255.0):
    """
    Args:
        img_gt (np.array): Ground Truth 이미지 (H, W, 3), uint8
        img_pred (np.array): 예측 이미지 (H, W, 3), uint8
        alpha_mask (np.array): GT의 알파 마스크 (H, W, 1), 0~1 float
        data_range (float): 픽셀 값의 최대 범위 (기본값 255.0)
    """
    mask = (alpha_mask > 0.0).astype(np.float32)

    num_masked_pixels = np.sum(mask) * 3
    
    if num_masked_pixels == 0:
        return 0.0

    diff_sq = (img_gt.astype(np.float32) - img_pred.astype(np.float32)) ** 2
    masked_mse = np.sum(diff_sq * mask) / num_masked_pixels
    
    if masked_mse == 0:
        return float('inf')

    masked_psnr = 10 * np.log10((data_range ** 2) / (masked_mse + 1e-10))
    
    return float(masked_psnr)

# ASAP regularization from LHM
# covs = gaussian_inter.get_covariance()
# loss_shape = reg_shape(covs)
def reg_shape(covs):
    # substract Identity matrix
    covs[:, 0, 0] = covs[:, 0, 0] - 1
    covs[:, 1, 1] = covs[:, 1, 1] - 1
    covs[:, 2, 2] = covs[:, 2, 2] - 1

    return (torch.linalg.matrix_norm(covs) ** 2).mean()
    # normed = torch.norm(covs, dim=1)
    # return normed.mean()

def reg_shape_2(covs):
    # covs shape: [N, 3, 3]
    avg_var = (covs[:, 0, 0] + covs[:, 1, 1] + covs[:, 2, 2]) / 3.0

    identity = torch.eye(3, device=covs.device).unsqueeze(0) # [1, 3, 3]
    target = avg_var.view(-1, 1, 1) * identity
    
    # diff = S_i - diag(1)
    diff = covs - target 
    loss = (torch.linalg.matrix_norm(diff, ord='fro')**2).mean()
    return loss

def reg_spherical(covs):
    w_covs = 1.0
    w_vars = 1.0

    covs_sq = covs ** 2
    loss_covs = (covs_sq[:, 0, 1] + covs_sq[:, 0, 2] + covs_sq[:, 1, 2]).mean()

    # vars_mean = (covs_sq[:, 0, 0] + covs_sq[:, 1, 1] + covs_sq[:, 2, 2]) / 3.0
    # loss_vars = (covs_sq[:, 0, 0] - vars_mean) ** 2 + (covs_sq[:, 1, 1] - vars_mean) ** 2 + (covs_sq[:, 1, 1] - vars_mean) ** 2
    # loss_vars = loss_vars.mean()
    
    sum_vars_0 = covs_sq[:, 0, 0] - covs_sq[:, 1, 1]
    sum_vars_1 = covs_sq[:, 0, 0] - covs_sq[:, 2, 2]
    sum_vars_2 = covs_sq[:, 1, 1] - covs_sq[:, 2, 2]

    loss_vars = (sum_vars_0 ** 2 + sum_vars_1 ** 2 + sum_vars_2 ** 2).mean()

    return w_covs * loss_covs + w_vars * loss_vars

def reg_needle(log_scales):
    mean_log_scale = torch.mean(log_scales, dim=1, keepdim=True)
    log_variance = torch.mean((log_scales - mean_log_scale).pow(2), dim=1)
    isotropy_loss = torch.mean(log_variance)
    
    return isotropy_loss

# ACAP regularization from LHM
# reg_acap = acap_reg(gaussian[0].offset_xyz)
def acap_reg(offsets, thres=0.05):
    # offsets: tensor with shape [N, 3]     
    # normed = torch.norm(offsets, dim=1)
    # # normed = normed - thres
    # # normed[normed < 0] = 0 # For elementwise max(normed, 0)
    # normed[normed < thres] = thres

    # return normed.mean()
    return F.relu(offsets.norm(dim=1) - thres).mean()

def asap_reg(scales, thres=0.6):
    # offsets: tensor with shape [N, 3]
    # scales_[scales_ < thres] = thres

    # return scales_.norm(dim=1).mean()
    return F.relu(scales - thres).norm(dim=1).mean()

def reg_to_orig_offset(new_offset, orig_offset):
    return (new_offset - orig_offset).norm(dim=1).mean()

def reg_offset(offsets):
    # offsets: tensor with shape [N, 3]
    # normed = torch.norm(offsets, dim=1)
    return offsets.norm(dim=1).mean()

def reg_scale(scale):
    # scale: tensor with shape [N, 3]
    # normed = torch.norm(scale, dim=1)
    # return normed.mean()
    return (scale ** 2).mean()

def get_tv_loss(tensor):
    # tensor: (1, 3, H, W)
    diff_h = torch.abs(tensor[:, :, 1:, :] - tensor[:, :, :-1, :])
    diff_w = torch.abs(tensor[:, :, :, 1:] - tensor[:, :, :, :-1])
    return diff_h.mean() + diff_w.mean()

def get_tv_loss_masked(tensor, mask):
    # tensor: (1, 3, H, W)
    # mask: (1, 1, H, W) 
    diff_h = torch.abs(tensor[..., 1:, :] - tensor[..., :-1, :])
    diff_w = torch.abs(tensor[..., :, 1:] - tensor[..., :, :-1])

    mask_h = mask[..., 1:, :] * mask[..., :-1, :]
    mask_w = mask[..., :, 1:] * mask[..., :, :-1]

    num_h = mask_h.sum() + 1e-8
    num_w = mask_w.sum() + 1e-8

    loss_h = (diff_h * mask_h).sum() / num_h
    loss_w = (diff_w * mask_w).sum() / num_w

    return loss_h + loss_w
