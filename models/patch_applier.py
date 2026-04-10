"""
可微补丁应用模块 (EfficientPatchApply)

使用 affine_grid + grid_sample 实现完全向量化的补丁平移，
保证梯度可以流回生成器，同时保证非补丁区域像素完全不变。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EfficientPatchApply(nn.Module):
    """
    可微补丁放置（向量化实现）

    核心思路:
      1. 将补丁嵌入全图画布左上角
      2. 用仿射矩阵 + grid_sample 将其平移到目标位置（可微）
      3. 用羽化掩码混合：x_adv = x*(1-mask) + patch*mask
    """

    def __init__(self, config):
        super().__init__()
        self.img_size      = config.img_size
        self.patch_h       = config.patch_h
        self.patch_w       = config.patch_w
        self.feather_radius = getattr(config, 'feather_radius', 3)

        # 预计算羽化掩码（边缘渐变，减少视觉突变）
        self.register_buffer('feather_mask', self._create_feather_mask())

    def _create_feather_mask(self) -> torch.Tensor:
        """生成边缘渐变的羽化掩码 (1, 1, patch_h, patch_w)"""
        mask = torch.ones(1, 1, self.patch_h, self.patch_w)
        r = self.feather_radius
        for i in range(r):
            alpha = (i + 1) / (r + 1)
            mask[:, :,  i,  :] *= alpha
            mask[:, :, -(i + 1), :] *= alpha
            mask[:, :,  :,  i] *= alpha
            mask[:, :,  :, -(i + 1)] *= alpha
        return mask

    def forward(self, x: torch.Tensor,
                patch: torch.Tensor,
                location: torch.Tensor):
        """
        Args:
            x:        (B, 3, H, W)  原始图像
            patch:    (B, 3, ph, pw) 生成的补丁
            location: (B, 2)         补丁左上角位置 [r, c]

        Returns:
            x_adv:  (B, 3, H, W)  对抗图像
            mask:   (B, 1, H, W)  补丁位置掩码
        """
        B, C, H, W = x.shape
        device = x.device

        # Step 1: 将补丁嵌入画布左上角
        canvas      = torch.zeros(B, C, H, W, device=device)
        mask_canvas = torch.zeros(B, 1, H, W, device=device)

        canvas[:, :, :self.patch_h, :self.patch_w]      = patch
        mask_canvas[:, :, :self.patch_h, :self.patch_w] = \
            self.feather_mask.expand(B, -1, -1, -1)

        # Step 2: 构造平移仿射矩阵（grid_sample 逆映射）
        r  = location[:, 0]   # (B,)
        c  = location[:, 1]   # (B,)
        tx = 2.0 * c / W      # 归一化平移量
        ty = 2.0 * r / H

        theta = torch.zeros(B, 2, 3, device=device)
        theta[:, 0, 0] =  1       # scale_x
        theta[:, 1, 1] =  1       # scale_y
        theta[:, 0, 2] = -tx      # 逆映射: 目标→源，取负号
        theta[:, 1, 2] = -ty

        grid = F.affine_grid(theta, [B, C, H, W], align_corners=False)

        # Step 3: 平移画布和掩码
        # 补丁内容用 bilinear 保证视觉平滑
        shifted_patch = F.grid_sample(canvas,      grid,
                                      mode='bilinear',
                                      padding_mode='zeros',
                                      align_corners=False)
        # 掩码用 nearest 避免 bilinear 插值将 mask 扩散到非补丁区域，
        # 否则会导致 x_adv 在非补丁区域被修改（max_diff ~0.7）
        shifted_mask  = F.grid_sample(mask_canvas, grid,
                                      mode='nearest',
                                      padding_mode='zeros',
                                      align_corners=False)

        # Step 4: 混合
        x_adv = x * (1 - shifted_mask) + shifted_patch * shifted_mask

        return x_adv, shifted_mask
