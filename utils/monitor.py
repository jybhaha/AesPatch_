"""
训练过程监控工具
在算法流程的每个关键步骤打印诊断信息，方便排查问题
"""
import time
import json
import torch
import numpy as np
from collections import defaultdict
from datetime import datetime

# 由 scripts/train.py 在启用文件日志时设置；梯度检查仅写入该文件，不打终端
GRADIENT_LOG_PATH = None


def _debug_log(hypothesis_id: str, location: str, message: str, data: dict) -> None:
    # #region agent log
    try:
        payload = {
            "sessionId": "81343d",
            "runId": "pre-fix",
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data,
            "timestamp": int(datetime.now().timestamp() * 1000),
        }
        with open("/root/.cursor/debug-81343d.log", "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=True) + "\n")
    except Exception:
        pass
    # #endregion


def set_gradient_log_path(path):
    """path 为 None 表示不记录梯度检查到文件（也不打终端）。"""
    global GRADIENT_LOG_PATH
    GRADIENT_LOG_PATH = path


# ─── ANSI 颜色常量 ──────────────────────────────────────────────────────────
_RESET  = "\033[0m"
_BOLD   = "\033[1m"
_GREEN  = "\033[92m"
_YELLOW = "\033[93m"
_BLUE   = "\033[94m"
_CYAN   = "\033[96m"
_RED    = "\033[91m"
_GRAY   = "\033[90m"


def _colored(text, color):
    return f"{color}{text}{_RESET}"


# ─── 步骤标题打印 ────────────────────────────────────────────────────────────
def print_step(step_name: str, extra: str = ""):
    """在每个算法步骤开始时打印分隔标题"""
    line = "─" * 60
    title = f"  STEP: {step_name}  "
    if extra:
        title += f"({extra})"
    print(f"\n{_colored(line, _GRAY)}")
    print(f"{_colored(title, _BOLD + _CYAN)}")
    print(f"{_colored(line, _GRAY)}")


# ─── Tensor 统计信息 ─────────────────────────────────────────────────────────
def tensor_stats(t: torch.Tensor, name: str = "tensor", indent: int = 2) -> str:
    """返回 Tensor 的统计摘要字符串（min/max/mean/std/含NaN检测）"""
    prefix = " " * indent
    if t.numel() == 0:
        return f"{prefix}{name}: [EMPTY]"

    with torch.no_grad():
        _debug_log(
            "H1_MONITOR_CUDA_UNSUPPORTED",
            "utils/monitor.py:tensor_stats:entry",
            "tensor_stats entry",
            {
                "name": name,
                "device": str(t.device),
                "dtype": str(t.dtype),
                "shape": list(t.shape),
                "is_cuda": bool(t.is_cuda),
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            },
        )
        try:
            # 在 CPU 上做监控统计，避免特定 CUDA 架构上基础统计算子不兼容导致训练中断
            t_f = t.detach().float().cpu()
            _debug_log(
                "H3_MONITOR_CPU_FALLBACK",
                "utils/monitor.py:tensor_stats:cpu_stats",
                "tensor stats moved to cpu",
                {
                    "name": name,
                    "src_device": str(t.device),
                    "stats_device": str(t_f.device),
                },
            )
            has_nan = torch.isnan(t_f).any().item()
            has_inf = torch.isinf(t_f).any().item()
            mn = t_f.min().item()
            mx = t_f.max().item()
            mu = t_f.mean().item()
            std = t_f.std().item()
        except Exception as e:
            _debug_log(
                "H2_MONITOR_OP_EXCEPTION",
                "utils/monitor.py:tensor_stats:exception",
                "tensor stats failed on current device",
                {
                    "name": name,
                    "device": str(t.device),
                    "dtype": str(t.dtype),
                    "exception_type": type(e).__name__,
                    "exception_msg": str(e),
                },
            )
            raise

    warn = ""
    if has_nan:
        warn += _colored(" [NaN!]", _RED)
    if has_inf:
        warn += _colored(" [Inf!]", _RED)

    return (
        f"{prefix}{_colored(name, _YELLOW)}: "
        f"shape={list(t.shape)}  "
        f"min={mn:.4f}  max={mx:.4f}  "
        f"mean={mu:.4f}  std={std:.4f}"
        f"{warn}"
    )


def print_tensor_stats(t: torch.Tensor, name: str = "tensor", indent: int = 2):
    print(tensor_stats(t, name, indent))


# ─── 步骤1: 数据批次 ─────────────────────────────────────────────────────────
def check_batch(images: torch.Tensor, scores: torch.Tensor,
                batch_idx: int, epoch: int):
    """数据加载后：打印批次图像和标注分数的基本统计"""
    print_step("数据批次加载", f"epoch={epoch}  batch={batch_idx}")
    print_tensor_stats(images, "images (B,3,H,W)")
    print_tensor_stats(scores, "aesthetic scores")

    with torch.no_grad():
        scores_cpu = scores.detach().cpu()
        _debug_log(
            "H4_CHECK_BATCH_HIST_CPU",
            "utils/monitor.py:check_batch:hist_cpu",
            "moved score histogram to cpu",
            {"scores_src_device": str(scores.device), "scores_hist_device": str(scores_cpu.device)},
        )
        score_hist = {}
        bins = [(1, 3), (3, 5), (5, 7), (7, 9), (9, 10.01)]
        labels = ["[1,3)", "[3,5)", "[5,7)", "[7,9)", "[9,10]"]
        for (lo, hi), lb in zip(bins, labels):
            cnt = ((scores_cpu >= lo) & (scores_cpu < hi)).sum().item()
            score_hist[lb] = cnt
    hist_str = "  ".join(f"{k}:{v}" for k, v in score_hist.items())
    print(f"  分数分布: {hist_str}")


# ─── 步骤2: 攻击目标确定 ──────────────────────────────────────────────────────
def check_attack_targets(direction: torch.Tensor,
                          target_scores: torch.Tensor,
                          original_scores: torch.Tensor):
    """确定攻击目标后：打印up/down比例与目标分数统计"""
    print_step("攻击目标确定")
    B = direction.size(0)
    n_up   = (direction == 0).sum().item()
    n_down = (direction == 1).sum().item()
    print(f"  batch_size={B}  "
          f"{_colored('up', _GREEN)}={n_up}  "
          f"{_colored('down', _RED)}={n_down}")
    print_tensor_stats(original_scores, "original_scores")
    print_tensor_stats(target_scores,   "target_scores  ")

    with torch.no_grad():
        delta = target_scores - original_scores
    print_tensor_stats(delta, "Δ(target-orig)  ")


# ─── 步骤3: 补丁生成 ─────────────────────────────────────────────────────────
def check_patch_generation(patches: torch.Tensor):
    """补丁生成后：检查补丁值域、饱和度、是否退化"""
    print_step("补丁生成 (PatchGenerator)")
    print_tensor_stats(patches, "patches (B,3,H,W)")

    with torch.no_grad():
        # 检查值域是否在 [0,1]（Sigmoid 输出应在此范围）
        out_of_range = ((patches < 0) | (patches > 1)).float().mean().item()
        # 检查批内方差（如果方差过低，说明模式坍缩）
        batch_var = patches.var(dim=0).mean().item()
        # 颜色饱和度估计
        max_ch = patches.max(dim=1)[0]
        min_ch = patches.min(dim=1)[0]
        sat = (max_ch - min_ch) / (max_ch + 1e-8)
        sat_mean = sat.mean().item()

    print(f"  值域越界比例: {out_of_range:.4f}  "
          f"(>0说明Sigmoid可能有问题)")
    print(f"  批内通道方差: {batch_var:.6f}  "
          f"{_colored('(过低→可能模式坍缩!)', _YELLOW) if batch_var < 1e-5 else ''}")
    print(f"  平均颜色饱和度: {sat_mean:.4f}  "
          f"{_colored('(>0.9→颜色过饱和!)', _YELLOW) if sat_mean > 0.9 else ''}")


# ─── 步骤4: 位置选择 ─────────────────────────────────────────────────────────
def check_location_selection(locations: torch.Tensor,
                              img_size: int,
                              patch_h: int, patch_w: int,
                              mode: str = "fixed_random"):
    """位置选择后：检查位置分布、越界情况"""
    print_step("位置选择", mode)
    print_tensor_stats(locations, "locations (B,2) [r,c]")

    with torch.no_grad():
        r_vals = locations[:, 0]
        c_vals = locations[:, 1]
        r_max = img_size - patch_h
        c_max = img_size - patch_w

        out_of_bound_r = ((r_vals < 0) | (r_vals > r_max)).sum().item()
        out_of_bound_c = ((c_vals < 0) | (c_vals > c_max)).sum().item()

        # 位置覆盖率（归一化到图像空间后的标准差）
        r_coverage = (r_vals / r_max).std().item() if r_max > 0 else 0
        c_coverage = (c_vals / c_max).std().item() if c_max > 0 else 0

    print(f"  r范围: [{r_vals.min().item():.0f}, {r_vals.max().item():.0f}]  "
          f"合法上界={r_max}  "
          f"{_colored(f'越界={out_of_bound_r}!', _RED) if out_of_bound_r > 0 else _colored('✓ 无越界', _GREEN)}")
    print(f"  c范围: [{c_vals.min().item():.0f}, {c_vals.max().item():.0f}]  "
          f"合法上界={c_max}  "
          f"{_colored(f'越界={out_of_bound_c}!', _RED) if out_of_bound_c > 0 else _colored('✓ 无越界', _GREEN)}")
    print(f"  位置多样性(std): r={r_coverage:.3f}  c={c_coverage:.3f}  "
          f"{_colored('(接近0→位置无多样性!)', _YELLOW) if r_coverage < 0.05 else ''}")


# ─── 步骤5: 补丁应用 ─────────────────────────────────────────────────────────
def check_patch_application(x: torch.Tensor,
                              x_adv: torch.Tensor,
                              mask: torch.Tensor,
                              patch_h: int = None,
                              patch_w: int = None):
    """补丁应用后：验证非补丁区域未被修改、补丁区域有效"""
    print_step("补丁应用 (EfficientPatchApply)")
    print_tensor_stats(x_adv, "x_adv (对抗图像)")
    print_tensor_stats(mask,  "mask  (补丁掩码)")

    with torch.no_grad():
        # 非补丁区域：mask 严格为 0 处（不含羽化边缘），要求 x_adv 与 x 一致
        # 使用 mask < 1e-6 定义真正非补丁区，羽化边缘 (0 < mask < 1) 会混合原图与补丁，允许有差异
        strict_non_patch = mask < 1e-6
        if strict_non_patch.any():
            non_patch_diff = ((x_adv - x) * strict_non_patch.float()).abs().max().item()
        else:
            non_patch_diff = 0.0
        # 补丁覆盖率：mask 的均值
        patch_area_ratio = mask.mean().item()

    status = _colored("✓ 正常", _GREEN) if non_patch_diff < 1e-4 \
              else _colored(f"✗ 非补丁区域被修改! max_diff={non_patch_diff:.6f}", _RED)
    print(f"  非补丁区域像素差异(max): {non_patch_diff:.2e}  {status}")

    # 期望面积比 = (patch_h * patch_w) / (H * W)，与 area_ratio 配置一致
    H, W = x.shape[2], x.shape[3]
    if patch_h is not None and patch_w is not None:
        expected_ratio = (patch_h * patch_w) / (H * W)
        print(f"  补丁面积占比: {patch_area_ratio:.4f}  (期望≈{expected_ratio:.4f})")
    else:
        print(f"  补丁面积占比: {patch_area_ratio:.4f}  (期望≈area_ratio)")


# ─── 步骤6: 损失计算 ─────────────────────────────────────────────────────────
def check_losses(loss_atk: float, loss_nat: float,
                 loss_perc: float, loss_div: float,
                 total_loss: float,
                 lambda_nat: float, lambda_perc: float, lambda_div: float):
    """损失计算后：打印各项损失及其加权比例"""
    print_step("损失计算")

    def _fmt(name, raw, weighted, color=_RESET):
        return (f"  {_colored(name, color)}: "
                f"raw={raw:.4f}  weighted={weighted:.4f}")

    print(_fmt("loss_atk  (攻击)",     loss_atk,  loss_atk,               _RED))
    print(_fmt("loss_nat  (自然度)",   loss_nat,  lambda_nat  * loss_nat,  _GREEN))
    print(_fmt("loss_perc (感知)",     loss_perc, lambda_perc * loss_perc, _BLUE))
    print(_fmt("loss_div  (多样性)",   loss_div,  lambda_div  * loss_div,  _YELLOW))
    print(f"  {_colored('total_loss', _BOLD)}: {total_loss:.4f}")

    # 预警
    if total_loss > 100:
        print(_colored("  ⚠ total_loss 异常偏大，请检查损失权重或梯度裁剪", _RED))
    if loss_atk < 1e-6:
        print(_colored("  ⚠ loss_atk ≈ 0，攻击损失过小或模型未正确前向", _YELLOW))


# ─── 步骤7: 模型预测分数 ─────────────────────────────────────────────────────
def check_model_scores(
    pred_adv: torch.Tensor,
    pred_clean: torch.Tensor,
    target_scores: torch.Tensor,
    direction: torch.Tensor,
    model_name: str = "primary",
    human_scores: torch.Tensor = None,
):
    """目标模型打分后：打印分数偏移（与 exp01 一致：Δ = pred_adv − pred_clean）"""
    print_step(f"模型评分 [{model_name}]")
    with torch.no_grad():
        shift = pred_adv - pred_clean
        up_mask = direction == 0
        down_mask = direction == 1
        asr_up = (
            (shift[up_mask] >= 1.0).float().mean().item()
            if up_mask.any()
            else float("nan")
        )
        asr_down = (
            ((-shift[down_mask]) >= 1.0).float().mean().item()
            if down_mask.any()
            else float("nan")
        )

    print_tensor_stats(pred_clean, "净图预测分")
    print_tensor_stats(pred_adv, "对抗预测分")
    print_tensor_stats(shift, "分数偏移 Δ(对净图)")
    if human_scores is not None:
        print_tensor_stats(human_scores, "数据集均分(参考)")
    print(f"  ASR(up,  Δ≥1): {asr_up:.2%}")
    print(f"  ASR(down,Δ≥1): {asr_down:.2%}")


# ─── Epoch 级别汇总 ──────────────────────────────────────────────────────────
def print_epoch_summary(epoch: int, total_epochs: int,
                         metrics: dict,
                         elapsed_sec: float,
                         phase: str = "train"):
    """每个 epoch 结束后打印汇总指标"""
    bar = "█" * int(epoch / total_epochs * 30) + "░" * (30 - int(epoch / total_epochs * 30))
    print(f"\n{'='*70}")
    print(f"  {_colored(f'Epoch {epoch}/{total_epochs}', _BOLD + _GREEN)}  "
          f"[{bar}]  phase={phase}  "
          f"耗时={elapsed_sec:.1f}s")
    print(f"{'='*70}")

    key_order = [
        'loss_total',
        'loss_atk',
        'loss_nat',
        'loss_perc',
        'loss_div',
        'loss_div_on_step',
        'score_shift',
        'asr',
    ]
    for k in key_order:
        if k in metrics:
            v = metrics[k]
            color = _RED if ('loss' in k and v > 10) else \
                    _GREEN if (k in ('asr', 'score_shift')) else _RESET
            print(f"  {k:<20} {_colored(f'{v:.4f}', color)}")

    # 其他指标
    for k, v in metrics.items():
        if k not in key_order and k != 'count':
            print(f"  {k:<20} {v:.4f}")

    print(f"{'='*70}\n")


# ─── 验证汇总 ────────────────────────────────────────────────────────────────
def print_val_summary(epoch: int, metrics: dict):
    """验证集结果汇总"""
    print(f"\n{_colored('>>> 验证集结果', _BOLD + _BLUE)}")
    for k, v in metrics.items():
        if k != 'count':
            print(f"    {k:<30} {v:.4f}")
    print()


# ─── 梯度监控 ────────────────────────────────────────────────────────────────
def check_gradients(model: torch.nn.Module, model_name: str = "generator",
                    top_n: int = 5):
    """反向传播后检查梯度健康状况（每 N step 调用一次）"""
    grad_norms = {}
    no_grad_params = []

    for name, p in model.named_parameters():
        if p.requires_grad:
            if p.grad is None:
                no_grad_params.append(name)
            else:
                grad_norms[name] = p.grad.norm().item()

    lines = [
        "",
        "─" * 60,
        f"  STEP: 梯度检查 [{model_name}]",
        "─" * 60,
    ]

    if no_grad_params:
        lines.append("  ⚠ 无梯度的参数:")
        for n in no_grad_params[:5]:
            lines.append(f"    - {n}")

    if grad_norms:
        sorted_norms = sorted(grad_norms.items(), key=lambda x: -x[1])
        lines.append(f"  梯度范数 Top-{top_n}:")
        for name, norm in sorted_norms[:top_n]:
            lines.append(f"    {norm:.4e}  {name}")
        all_norms = list(grad_norms.values())
        lines.append(
            f"  总体: max={max(all_norms):.4e}  "
            f"min={min(all_norms):.4e}  "
            f"mean={np.mean(all_norms):.4e}"
        )

    path = GRADIENT_LOG_PATH
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except OSError:
        pass


# ─── 全局计时器 ──────────────────────────────────────────────────────────────
class StepTimer:
    """记录各步骤耗时"""
    def __init__(self):
        self._times: dict = defaultdict(list)
        self._start: dict = {}

    def start(self, name: str):
        self._start[name] = time.perf_counter()

    def end(self, name: str):
        if name in self._start:
            elapsed = time.perf_counter() - self._start.pop(name)
            self._times[name].append(elapsed)

    def report(self):
        print(f"\n{_colored('步骤耗时统计', _BOLD + _CYAN)}")
        for name, times in self._times.items():
            avg = np.mean(times)
            total = np.sum(times)
            print(f"  {name:<35} avg={avg*1000:.1f}ms  total={total:.2f}s")


# ─── 全局单例 ────────────────────────────────────────────────────────────────
TIMER = StepTimer()
