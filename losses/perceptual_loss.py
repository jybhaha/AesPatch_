"""
感知损失 (PerceptualLoss)
约束补丁区域在 VGG 特征空间接近原图对应区域，减少噪声纹理。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class PerceptualLoss(nn.Module):
    """
    基于预训练 VGG16 的感知损失

    只惩罚补丁区域的特征差异（非补丁区域像素完全不变，差异恒为 0）。
    低层特征权重更高，关注纹理真实感。
    """

    def __init__(self):
        super().__init__()
        vgg = torchvision.models.vgg16(
            weights=torchvision.models.VGG16_Weights.DEFAULT).features

        self.blocks = nn.ModuleList([
            vgg[:4],    # relu1_2
            vgg[4:9],   # relu2_2
            vgg[9:16],  # relu3_3
            vgg[16:23], # relu4_3
        ])
        for p in self.parameters():
            p.requires_grad = False

        self.weights = [1.0, 0.75, 0.5, 0.25]

    def forward(self, x: torch.Tensor,
                x_adv: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:     (B, 3, H, W) 原始图像
            x_adv: (B, 3, H, W) 对抗图像
            mask:  (B, 1, H, W) 补丁掩码
        """
        loss    = 0.0
        feat_x  = x
        feat_adv = x_adv

        for i, block in enumerate(self.blocks):
            feat_x   = block(feat_x)
            feat_adv = block(feat_adv)

            m = F.interpolate(mask, size=feat_x.shape[2:],
                              mode='bilinear', align_corners=False)
            diff = (feat_x - feat_adv) * m
            loss += self.weights[i] * diff.abs().mean()

        return loss


class DiversityRegularizer(nn.Module):
    """
    补丁多样性正则化
    对同一输入用不同噪声生成多个补丁，约束它们的差异性（避免模式坍缩）
    """

    def __init__(self, n_samples: int = 4):
        super().__init__()
        self.n_samples = n_samples

    def forward(self, generator, x: torch.Tensor,
                target_score: torch.Tensor,
                direction: torch.Tensor) -> torch.Tensor:
        patches = []
        for _ in range(self.n_samples):
            z = torch.randn(x.size(0), generator.z_dim, device=x.device)
            p = generator(x, z, target_score, direction)
            patches.append(p)

        diversity_loss = torch.tensor(0.0, device=x.device)
        count = 0
        for i in range(self.n_samples):
            for j in range(i + 1, self.n_samples):
                diversity_loss = diversity_loss - F.l1_loss(patches[i], patches[j])
                count += 1

        return diversity_loss / count   # 负值，最小化 = 最大化多样性
