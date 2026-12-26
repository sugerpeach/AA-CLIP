# 同时用于文本和视觉编码起的通用残差适配器

import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualAdapter(nn.Module):
    def __init__(self, dim: int, residual_weight: float=0.1):
        super(ResidualAdapter, self).__init__()
        self.fc = nn.Sequential(nn.Linear(dim, dim, bias=False), nn.LeakyReLU())
        self.residual_weight = residual_weight

    def forward(self, x):
        h = self.fc(x)
        h_adapted = F.normalize(h, dim=-1) * x.norm(dim=-1, keepdim=True)
        return (1 - self.residual_weight) * x + self.residual_weight * h_adapted
        

class ProjectionHead(nn.Module):
    """
    将特征投影到共享的嵌入空间
    """

    def __init__(
        self,
        c_in: int,
        c_out: int,
        relu: bool = True,
    ):
        super(ProjectionHead, self).__init__()
        if relu:
            self.fc = nn.Sequential(
                nn.Linear(c_in, c_out, bias=False), nn.LeakyReLU()
            )
        else:
            self.fc = nn.Linear(c_in, c_out, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        return x