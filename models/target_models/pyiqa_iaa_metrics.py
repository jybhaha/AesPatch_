"""
基于 pyiqa 的 IAA / AVA 对齐指标加载器。

使用与 MUSIQ/LAION 相同的约定：forward 输入为 **ImageNet 归一化** 图像（与 AVA 数据管线一致），
内部反归一化到 [0,1] 再送入 pyiqa（其 InferenceModel 要求 [0,1]）。

训练时必须 create_metric(..., as_loss=True, loss_reduction='none')，否则 pyiqa 在 forward 内
torch.set_grad_enabled(False)，攻击损失无法回传到生成器。
"""
from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# 配置名 -> pyiqa DEFAULT_CONFIGS 键（带连字符）
PYIQA_IAA_METRIC_ALIASES: dict[str, str] = {
    "MUSIQ_AVA": "musiq-ava",
    "TOPIQ_IAA_RES50": "topiq_iaa_res50",
    "TOPIQ_IAA_SWIN": "topiq_iaa",
}


class PyIQAImageNetAdapter(nn.Module):
    """ImageNet 归一化张量 -> [0,1] -> pyiqa InferenceModel。"""

    def __init__(self, metric: nn.Module):
        super().__init__()
        self.metric = metric

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = IMAGENET_MEAN.to(device=x.device, dtype=x.dtype)
        s = IMAGENET_STD.to(device=x.device, dtype=x.dtype)
        x01 = (x * s + m).clamp(0, 1)
        out = self.metric(x01)
        if isinstance(out, (list, tuple)):
            out = out[0]
        return out.view(-1)


def load_pyiqa_iaa(name_or_alias: str, path: Optional[str] = None) -> nn.Module:
    """
    Args:
        name_or_alias: pyiqa 指标键（如 topiq_iaa_res50）或本模块别名（如 MUSIQ_AVA）
        path: 本地权重文件；空/auto 则用 pyiqa 默认下载
    """
    import pyiqa

    u = name_or_alias.strip()
    metric_key = PYIQA_IAA_METRIC_ALIASES.get(u.upper().replace("-", "_"), u)
    if metric_key not in pyiqa.list_models():
        raise ValueError(
            f"未知 pyiqa 指标键: {metric_key!r}（自 {name_or_alias!r}），"
            f"请检查 models/target_models/pyiqa_iaa_metrics.PYIQA_IAA_METRIC_ALIASES"
        )

    p = (path or "").strip()
    use_auto = p in ("", "auto", "download", "null", "none") or p.lower() == "null"
    kwargs: dict = {"as_loss": True, "loss_reduction": "none"}
    if not use_auto:
        ckpt = os.path.expanduser(p)
        if os.path.isfile(ckpt):
            kwargs["pretrained_model_path"] = ckpt
        else:
            print(f"  [PyIQA-IAA] 警告: 权重路径无效 ({path!r})，改用默认预训练。")

    metric = pyiqa.create_metric(metric_key, **kwargs)
    return PyIQAImageNetAdapter(metric)
