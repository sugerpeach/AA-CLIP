"""AA-CLIP 的像素级监督与文本解耦损失。"""

import torch
from torch import nn


class FocalLoss(nn.Module):
    """输入为 softmax 概率。保留原实现的类别权重与标签平滑约定。

    参考 https://github.com/Hsuxu/Loss_ToolBox-PyTorch/blob/master/FocalLoss/FocalLoss.py
    """

    def __init__(self, apply_nonlin=None, alpha=None, gamma=2, balance_index=0,
                 smooth=1e-5, size_average=True):
        super().__init__()
        self.apply_nonlin = apply_nonlin
        self.alpha = alpha
        self.gamma = gamma
        self.balance_index = balance_index
        self.smooth = 0.0 if smooth is None else smooth
        self.size_average = size_average
        if not 0 <= self.smooth <= 1:
            raise ValueError("smooth must be in [0, 1]")

    def forward(self, logit, target):
        probs = self.apply_nonlin(logit) if self.apply_nonlin else logit
        classes = probs.shape[1]
        indices = target.long().reshape(probs.shape[0], 1, *probs.shape[2:])
        pt = probs.gather(1, indices).squeeze(1)
        if self.smooth:
            # 与平滑后的 one-hot 加权和等价，避免在 CPU 上构造逐像素标签。
            others = probs.sum(dim=1) - pt
            pt = (1 - self.smooth) * pt + self.smooth * others / (classes - 1) + self.smooth
        pt = pt.clamp(min=torch.finfo(probs.dtype).tiny, max=1)
        loss = -(1 - pt).pow(self.gamma) * pt.log()
        if self.alpha is not None:
            if isinstance(self.alpha, float):
                weights = probs.new_full((classes,), 1 - self.alpha)
                weights[self.balance_index] = self.alpha
            else:
                weights = torch.as_tensor(self.alpha, device=probs.device, dtype=probs.dtype)
                weights = weights / weights.sum()
            loss = loss * weights[indices.squeeze(1)]
        return loss.mean() if self.size_average else loss.reshape(-1)


class BinaryDiceLoss(nn.Module):
    def forward(self, inputs, targets):
        x, y = inputs.flatten(1), targets.flatten(1)
        overlap = 2 * (x * y).sum(dim=1) + 1
        return 1 - (overlap / (x.sum(dim=1) + y.sum(dim=1) + 1)).mean()


_focal = FocalLoss()
_dice = BinaryDiceLoss()


def segmentation_loss(preds, masks):
    """preds 为 [B, 2, H, W]，masks 为 [B, 1, H, W] 或 [B, H, W]。"""
    if masks.ndim == 4:
        masks = masks.squeeze(1)
    masks = masks.to(dtype=preds.dtype)
    return (
        _focal(preds, masks)
        + _dice(preds[:, 0], 1 - masks)
        + _dice(preds[:, 1], masks)
    )


def disentangle_loss(text_anchors):
    """沿特征维求内积，按官方训练代码先对 batch 求均值再平方。"""
    similarity = (text_anchors[..., 0] * text_anchors[..., 1]).sum(dim=-1)
    return similarity.mean().square()
