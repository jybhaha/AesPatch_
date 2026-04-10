"""
自然度损失 (NaturalnessLoss)
内部三子项权重可由配置指定（默认 color:0.4 + smooth:0.3 + context:0.3），
整体强度仍由 lambda_nat 控制。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class NaturalnessLoss(nn.Module):
    """
    补丁视觉自然度约束

    子项:
        color_harmony  : 补丁颜色与周围区域匹配 + 饱和度约束
        smoothness     : 补丁内部 Total Variation（含平滑约束）
        context        : 补丁边缘梯度与原图一致
    """

    def __init__(
        self,
        w_color: float = 0.4,
        w_smooth: float = 0.3,
        w_context: float = 0.3,
    ):
        super().__init__()
        if w_color < 0 or w_smooth < 0 or w_context < 0:
            raise ValueError("nat_weight_* 必须为非负数")
        if w_color + w_smooth + w_context <= 0:
            raise ValueError("nat_weight_color+smooth+context 之和必须大于 0")

        self.register_buffer("_wc", torch.tensor(float(w_color)))
        self.register_buffer("_ws", torch.tensor(float(w_smooth)))
        self.register_buffer("_wx", torch.tensor(float(w_context)))

    def forward(self, x: torch.Tensor, x_adv: torch.Tensor,
                patch: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        loss_color   = self._color_harmony(x, x_adv, mask)
        loss_smooth  = self._smoothness(patch)
        loss_context = self._context_consistency(x, x_adv, mask)

        return (self._wc * loss_color +
                self._ws * loss_smooth +
                self._wx * loss_context)

    def _color_harmony(self, x, x_adv, mask):
        """补丁区域颜色均值与周围区域匹配 + 过饱和惩罚"""
        expanded  = F.max_pool2d(mask, kernel_size=11, stride=1, padding=5)
        surround  = (expanded - mask).clamp(0, 1)

        patch_mean   = (x_adv * mask).sum(dim=[2, 3]) / (mask.sum(dim=[2, 3]) + 1e-8)
        surround_mean = (x * surround).sum(dim=[2, 3]) / (surround.sum(dim=[2, 3]) + 1e-8)

        patch_pixels = x_adv * mask
        max_ch = patch_pixels.max(dim=1)[0]
        min_ch = patch_pixels.min(dim=1)[0]
        saturation = (max_ch - min_ch) / (max_ch + 1e-8)
        mask_1ch   = mask[:, 0, :, :]
        sat_penalty = (F.relu(saturation - 0.9) * mask_1ch).sum() / (mask_1ch.sum() + 1e-8)

        return F.mse_loss(patch_mean, surround_mean) + 0.1 * sat_penalty

    def _smoothness(self, patch):
        """Total Variation：约束补丁内部平滑度"""
        tv_h = (patch[:, :,  1:, :] - patch[:, :, :-1, :]).abs().mean()
        tv_w = (patch[:, :, :,  1:] - patch[:, :, :, :-1]).abs().mean()
        return tv_h + tv_w

    def _context_consistency(self, x, x_adv, mask):
        """补丁边缘梯度与原图保持一致"""
        dilated  = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
        eroded   = -F.max_pool2d(-mask, kernel_size=3, stride=1, padding=1)
        edge     = (dilated - eroded).clamp(0, 1)

        grad_x_h   = x[:, :,  1:, :]   - x[:, :, :-1, :]
        grad_adv_h = x_adv[:, :, 1:, :] - x_adv[:, :, :-1, :]
        grad_x_w   = x[:, :, :,  1:]   - x[:, :, :, :-1]
        grad_adv_w = x_adv[:, :, :, 1:] - x_adv[:, :, :, :-1]

        edge_h = edge[:, :, 1:, :]
        edge_w = edge[:, :, :, 1:]

        loss_h = (edge_h * (grad_x_h - grad_adv_h).abs()).mean()
        loss_w = (edge_w * (grad_x_w - grad_adv_w).abs()).mean()
        return loss_h + loss_w
