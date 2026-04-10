"""
攻击损失函数：支持 up / down / both / delta / universal 模式
以及 asr_*：与验证指标一致，优化「相对净图预测」的位移达到 asr_threshold
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttackLoss(nn.Module):
    """
    统一攻击损失

    mode:
        'up'        最大化分数（MSE 到 target_up）
        'down'      最小化分数（MSE 到 target_down）
        'both'      随机 up/down，MSE 到对应 target
        'asr_up'    仅升分：hinge，使 (pred_adv - pred_clean) ≥ asr_threshold
        'asr_down'  仅降分：hinge，使 (pred_clean - pred_adv) ≥ asr_threshold
        'asr_both'  与 both 相同方向采样，但损失为上述相对位移 hinge（需 pred_clean）
        'delta'     精确偏移目标
        'universal' 无目标最大化偏移幅度
    """

    def __init__(self, mode: str = "both", margin: float = 0.5, asr_threshold: float = 1.0):
        super().__init__()
        self.mode = mode
        self.margin = margin
        self.asr_threshold = float(asr_threshold)

    def forward(
        self,
        pred_score: torch.Tensor,
        original_score: torch.Tensor = None,
        target_score: torch.Tensor = None,
        direction: torch.Tensor = None,
        delta: torch.Tensor = None,
        pred_clean: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            pred_score:     (B,) 对抗图在该 IAA 上的预测分数
            original_score: (B,) 人类标注（both/MSE 模式未用于 asr_*）
            target_score:   (B,) 目标分数（MSE 模式）
            direction:      (B,) 0=up, 1=down（both / asr_both 时必须）
            pred_clean:     (B,) 净图在同一 IAA 上的预测（asr_* 必须）
        """
        if self.mode in ("asr_both", "asr_up", "asr_down"):
            if pred_clean is None:
                raise ValueError(f"AttackLoss(mode={self.mode!r}) 需要 forward(..., pred_clean=...)")
            return self._relative_asr_loss(pred_score, pred_clean, direction)

        if self.mode == "up":
            loss = F.mse_loss(pred_score, target_score)

        elif self.mode == "down":
            loss = F.mse_loss(pred_score, target_score)

        elif self.mode == "both":
            loss = F.mse_loss(pred_score, target_score)

        elif self.mode == "delta":
            assert delta is not None, "delta 模式需提供 delta 参数"
            tgt = (original_score + delta).clamp(1.0, 10.0)
            loss = F.mse_loss(pred_score, tgt)

        elif self.mode == "universal":
            shift = (pred_score - original_score).abs()
            loss = -shift.mean()

        else:
            raise ValueError(f"未知攻击模式: {self.mode}")

        return loss

    def _relative_asr_loss(
        self,
        pred_adv: torch.Tensor,
        pred_clean: torch.Tensor,
        direction: torch.Tensor,
    ) -> torch.Tensor:
        """
        与 trainers._compute_asr 一致的成功条件，用 hinge 得到可微目标：
        up:   (pred_adv - pred_clean) >= thr  →  relu(thr - shift)
        down: (pred_clean - pred_adv) >= thr  →  relu(shift + thr)
        """
        thr = self.asr_threshold
        shift = pred_adv - pred_clean

        if self.mode == "asr_up":
            return F.relu(thr - shift).mean()

        if self.mode == "asr_down":
            return F.relu(shift + thr).mean()

        # asr_both
        assert direction is not None, "asr_both 需要 direction"
        up_hinge = F.relu(thr - shift)
        down_hinge = F.relu(shift + thr)
        m = direction.float()
        per = (1.0 - m) * up_hinge + m * down_hinge
        return per.mean()
