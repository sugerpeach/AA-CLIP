"""图像与正常、异常文本锚点的匹配。"""

from math import isqrt

import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur


def calculate_similarity_map(
    patch_features, epoch_text_feature, img_size, test=False, domain="Medical"
):
    """训练返回双通道概率，推理返回单通道异常分数。"""
    scores = 100.0 * torch.matmul(patch_features, epoch_text_feature)
    batch, patches, channels = scores.shape
    side = isqrt(patches)
    if side * side != patches or channels != 2:
        raise ValueError(f"Expected square patch grid and two anchors, got {scores.shape}")
    grid = scores.transpose(1, 2).reshape(batch, channels, side, side)
    if test:
        kernel, sigma = (7, 1.0) if domain == "Industrial" else (9, 1.5)
        grid = (grid[:, 1:2] + 1 - grid[:, 0:1]) / 2
        # 反射填充要求 padding 小于输入边长。
        kernel = min(kernel, 2 * side - 1)
        if kernel > 1:
            grid = gaussian_blur(grid, [kernel, kernel], [sigma, sigma])
    resized = F.interpolate(grid, size=img_size, mode="bilinear", align_corners=True)
    return resized if test else resized.softmax(dim=1)


def compute_image_similarity(image_features, text_anchors):
    """支持单类 [D, 2] 和批量 [B, D, 2]，返回未缩放的分类 logits。"""
    return (image_features.unsqueeze(1) @ text_anchors).squeeze(1)
