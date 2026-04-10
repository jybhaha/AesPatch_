"""
NIMA 目标模型：基于 pyiqa (IQA-PyTorch) 实现。
文档: https://iqa-pytorch.readthedocs.io/en/latest/
"""
from __future__ import annotations

import os
from typing import Optional

import timm
import torch.nn as nn

from pyiqa.archs.nima_arch import NIMA


def _default_cached_nima_ckpt(base_model_name: str, train_dataset: str) -> Optional[str]:
    if base_model_name == "vgg16" and train_dataset == "ava":
        return os.path.expanduser("~/.cache/torch/hub/pyiqa/NIMA_VGG16_ava-dc4e8265.pth")
    if base_model_name == "inception_resnet_v2" and train_dataset == "ava":
        return os.path.expanduser("~/.cache/torch/hub/pyiqa/NIMA_InceptionV2_ava-b0c77c00.pth")
    return None


def _resolve_nima_backbone(name: str) -> tuple[str, str]:
    """
    将配置中的模型名映射为 pyiqa NIMA 的 (base_model_name, train_dataset)。
    train_dataset 决定 default_model_urls 的键，如 vgg16-ava。
    """
    u = name.upper()
    if "VGG" in u:
        return "vgg16", "ava"
    if "INCEP" in u or "INCEPT" in u:
        return "inception_resnet_v2", "ava"
    return "vgg16", "ava"


def load_nima(name: str, path: Optional[str]) -> nn.Module:
    """
    加载 pyiqa 的 NIMA（AVA 预训练）。

    Args:
        name: 如 NIMA_VGG、NIMA_Incep
        path: 本地权重路径；若为 None、空字符串或 \"auto\"，则从 pyiqa 官方 URL 自动下载。

    Returns:
        与 AesPatch 训练器兼容的模块：forward(x) -> (B, 1) MOS，与原有 Σ i·p_i 一致。
    """
    base_model_name, train_dataset = _resolve_nima_backbone(name)

    p = (path or "").strip()
    use_auto = p in ("", "auto", "download", "null", "none") or p.lower() == "null"
    use_local = (not use_auto) and os.path.isfile(os.path.expanduser(p))
    if use_auto:
        cached_ckpt = _default_cached_nima_ckpt(base_model_name, train_dataset)
        if cached_ckpt and os.path.isfile(cached_ckpt):
            p = cached_ckpt
            use_auto = False
            use_local = True

    if use_local:
        ckpt = os.path.expanduser(p)
        # pyiqa NIMA.__init__ 硬编码 timm.create_model(..., pretrained=True)，
        # 离线环境会触发 HuggingFace 下载超时。本地 ckpt 已包含完整权重，
        # 骨干无需联网预训练，临时 monkeypatch 强制 pretrained=False。
        _orig_create_model = timm.create_model
        try:
            def _create_model_force_local(*args, **kwargs):
                kwargs["pretrained"] = False
                return _orig_create_model(*args, **kwargs)
            timm.create_model = _create_model_force_local
            model = NIMA(
                base_model_name=base_model_name,
                train_dataset=train_dataset,
                num_classes=10,
                pretrained=True,
                pretrained_model_path=ckpt,
            )
        finally:
            timm.create_model = _orig_create_model
    else:
        if not use_auto and p:
            print(
                f"  [NIMA] 警告: 路径不存在或未指定 ({path!r})，改为使用 pyiqa 自动下载权重。"
            )
        model = NIMA(
            base_model_name=base_model_name,
            train_dataset=train_dataset,
            num_classes=10,
            pretrained=True,
            pretrained_model_path=None,
        )

    return model
