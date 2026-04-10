"""
补丁生成器 (PatchGenerator)
条件式生成对抗补丁：基于输入图像特征 + 随机噪声 + 攻击方向 + 目标分数
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class PatchGenerator(nn.Module):
    """
    条件式补丁生成器
    输入: 图像全局特征 + 随机噪声 + 目标分数 + 攻击方向
    输出: 视觉自然的对抗补丁  (B, 3, patch_h, patch_w)

    网络结构:
        ResNet34 编码器(冻结) -> 全连接特征融合 -> 反卷积上采样 -> 精细化模块
    """

    def __init__(self, config):
        super().__init__()
        self.img_size  = config.img_size   # 224
        self.patch_h   = config.patch_h    # 50
        self.patch_w   = config.patch_w    # 50
        self.z_dim     = config.z_dim      # 128
        self.feat_dim  = config.feat_dim   # 512

        # ── 图像编码器（冻结 ResNet34 预训练权重）─────────────────────────────
        backbone = torchvision.models.resnet34(
            weights=torchvision.models.ResNet34_Weights.DEFAULT)
        self.encoder = nn.Sequential(*list(backbone.children())[:-1])  # -> (B,512,1,1)
        for p in self.encoder.parameters():
            p.requires_grad = False

        # ── 条件嵌入 ──────────────────────────────────────────────────────────
        self.score_embed = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 128)
        )
        self.direction_embed = nn.Embedding(2, 64)  # 0=up, 1=down

        # ── 主生成网络 ─────────────────────────────────────────────────────────
        # 输入维度: 512(图像) + 128(噪声) + 128(分数) + 64(方向) = 832
        input_dim = self.feat_dim + self.z_dim + 128 + 64

        self.fc = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 256 * 4 * 4),
            nn.BatchNorm1d(256 * 4 * 4),
            nn.ReLU()
        )

        # 反卷积上采样: 4x4 -> 8 -> 16 -> 32 -> ~64
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )

        # 精细化模块：提升视觉质量
        self.refine = nn.Sequential(
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 3, 1, 1, 0),
            nn.Sigmoid()  # 输出 [0, 1]
        )

        # 自适应调整到精确补丁尺寸
        self.adaptive_resize = nn.AdaptiveAvgPool2d((self.patch_h, self.patch_w))

    def forward(self, x: torch.Tensor, z: torch.Tensor,
                target_score: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:            (B, 3, 224, 224)  输入图像
            z:            (B, z_dim)         随机噪声
            target_score: (B, 1)             目标分数（已归一化到 [0,1]）
            direction:    (B,)               攻击方向  0=up, 1=down

        Returns:
            patch: (B, 3, patch_h, patch_w)
        """
        # 提取图像特征（冻结，不参与反向传播）
        with torch.no_grad():
            img_feat = self.encoder(x).flatten(1)       # (B, 512)
        if getattr(self, "_exp_ablate_image", False):
            img_feat = torch.zeros_like(img_feat)

        # 条件嵌入
        score_feat = self.score_embed(target_score)      # (B, 128)
        if getattr(self, "_exp_ablate_score", False):
            score_feat = torch.zeros_like(score_feat)
        dir_feat   = self.direction_embed(direction)     # (B, 64)
        z_use = torch.zeros_like(z) if getattr(self, "_exp_ablate_z", False) else z

        # 拼接所有条件
        cond = torch.cat([img_feat, z_use, score_feat, dir_feat], dim=1)  # (B, 832)

        # 生成
        h = self.fc(cond)                                # (B, 16384)
        h = h.view(-1, 256, 4, 4)                       # (B, 256, 4, 4)
        h = self.decoder(h)                              # (B, 32, ~64, ~64)
        h = self.adaptive_resize(h)                      # (B, 32, patch_h, patch_w)
        patch = self.refine(h)                           # (B, 3, patch_h, patch_w)

        return patch

    def count_parameters(self) -> int:
        """可训练参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def compute_patch_size(img_size: int, area_ratio: float) -> int:
    """
    根据面积比例计算正方形补丁边长

    Args:
        img_size:   图像边长（假设正方形）
        area_ratio: 面积比例，如 0.05 表示 5%
    Returns:
        patch_size: 整数边长
    """
    total_pixels = img_size * img_size
    patch_pixels = total_pixels * area_ratio
    patch_size = int(math.sqrt(patch_pixels))
    actual_ratio = (patch_size ** 2) / total_pixels
    print(f"[PatchSize] 目标面积比: {area_ratio:.2%}  "
          f"补丁尺寸: {patch_size}x{patch_size}  "
          f"实际面积比: {actual_ratio:.2%}")
    return patch_size
