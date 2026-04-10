"""
LAION-Aesthetics 目标模型加载器（基于 pyiqa 的 laion_aes）。
forward 输入为 ImageNet 归一化图像，输出为每张图的标量审美分数。
"""
from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class LAIONAestheticsAdapter(nn.Module):
    def __init__(self, metric: nn.Module):
        super().__init__()
        self.metric = metric

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 训练器输入是 ImageNet 归一化域，laion_aes 评估需 [0,1]
        x01 = (x * IMAGENET_STD.to(x.device) + IMAGENET_MEAN.to(x.device)).clamp(0, 1)
        out = self.metric(x01)
        return out.view(-1)


def load_laion_aesthetics(path: Optional[str]) -> nn.Module:
    """
    Args:
        path:
          - "auto"/空: 使用 pyiqa 默认预训练权重
          - 有效文件路径: 使用该本地权重
    """
    import pyiqa

    p = (path or "").strip()
    use_auto = p in ("", "auto", "download", "null", "none") or p.lower() == "null"
    kwargs = {}
    if not use_auto:
        ckpt = os.path.expanduser(p)
        if os.path.isfile(ckpt):
            kwargs["pretrained_model_path"] = ckpt
        else:
            print(f"  [LAION] 警告: 路径不存在 ({path!r})，改为使用 pyiqa 默认权重。")

    kwargs.setdefault("as_loss", True)
    kwargs.setdefault("loss_reduction", "none")
    metric = pyiqa.create_metric("laion_aes", **kwargs)
    return LAIONAestheticsAdapter(metric)

