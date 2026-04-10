"""
AesPatch 主训练器
────────────────────────────────────────────────────────────────
监控策略（每步均有打印，方便快速定位问题）:

  STEP 1  数据批次加载       check_batch()
  STEP 2  攻击目标确定       check_attack_targets()
  STEP 3  补丁生成          check_patch_generation()
  STEP 4  位置选择          check_location_selection()
  STEP 5  补丁应用          check_patch_application()
  STEP 6  损失计算          check_losses()
  STEP 7  模型打分          check_model_scores()
  STEP 8  梯度检查          check_gradients()  (每 grad_check_every 步一次)
  EPOCH   epoch 汇总        print_epoch_summary()
  VAL     验证集汇总         print_val_summary()
────────────────────────────────────────────────────────────────
通过 config.verbose_steps 控制详细打印的 batch 索引（如 [0, 50, 100]）
每 config.log_every_epoch 个 epoch 打印一次完整 epoch 汇总
"""
import os
import time
from collections import defaultdict
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn import DataParallel as DP
from torch.utils.tensorboard import SummaryWriter

from models import PatchGenerator, AttentionGuidedLocator, EfficientPatchApply, clamp_location
from losses import AttackLoss, NaturalnessLoss, PerceptualLoss, DiversityRegularizer
from utils.monitor import (
    check_batch, check_attack_targets, check_patch_generation,
    check_location_selection, check_patch_application,
    check_losses, check_model_scores, check_gradients,
    print_epoch_summary, print_val_summary, TIMER
)


class AesPatchTrainer:
    """
    AesPatch 完整训练器

    config 需要包含以下字段（见 configs/default.yaml）:
        device, img_size, patch_h, patch_w, z_dim, feat_dim
        attack_mode（含 asr_both / asr_up / asr_down 时攻击损失为相对净图 hinge）,
        target_up_score, target_down_score, asr_threshold
        lambda_nat, lambda_perc, lambda_div
        nat_weight_color, nat_weight_smooth, nat_weight_context（可选，默认 0.4/0.3/0.3）
        lr_generator, grad_clip, T_0
        diversity_every, log_every_epoch, verbose_steps, grad_check_every
        save_dir, log_dir, num_epochs, warmup_epochs
        target_model_paths
        balance_attack_loss (可选): 为 true 时启用多目标 attack 平衡（见 attack_loss_balance_strategy）
        attack_loss_balance_strategy (可选): none | mean | inverse_abs | ema_inverse
            - none / mean: 各头直接平均（mean 为显式别名）
            - inverse_abs: 各头 li/|li| 再平均（旧版；前向 loss_atk 常≈1）
            - ema_inverse: 按各头 |loss| 的 EMA 反比加权再平均；可配 attack_loss_ema_min_share 防难头被压没
        attack_loss_ema_decay (可选): ema_inverse 时 EMA 衰减，默认 0.99
        attack_loss_ema_min_share (可选): ema_inverse 时归一化后每头权重下限（≤1/N），默认 0 表示不启用
        attack_loss_head_weights (可选): 各头 L_atk 合并前乘以该系数；ema_inverse 的 EMA 只用未加权 raw，避免「加权」与「反比权重」打架
        val_best_metric (可选): primary_asr | weighted_val_asr | min_val_asr，用于保存 checkpoint_best
        val_best_asr_weights (可选): weighted_val_asr 时各头验证 ASR 的权重（未给则等权）
        first_joint_lr_scale (可选): 默认 1.0。仅当 epoch == warmup_epochs+1 时，将优化器 lr 乘该系数一次，
            缓和 warmup 结束进入 joint 后首个 epoch 的波动（与 cosine 调度叠加时尤甚）。
    """

    def __init__(self, config, target_model_loader_fn):
        """
        Args:
            config: 配置对象（支持 dict 或 argparse.Namespace）
            target_model_loader_fn: 函数 (name, path) -> nn.Module
        """
        self.config = config
        self.device = torch.device(config.device)
        self.distributed = bool(getattr(config, "distributed", False))
        self.data_parallel = bool(getattr(config, "data_parallel", False))
        self.rank = int(getattr(config, "rank", 0))
        self.world_size = int(getattr(config, "world_size", 1))
        self.is_main_process = bool(getattr(config, "is_main_process", self.rank == 0))

        if self.is_main_process:
            print("\n" + "=" * 70)
            print("  AesPatch Trainer 初始化")
            print("=" * 70)

        # ── 模型初始化 ─────────────────────────────────────────────────────────
        if self.is_main_process:
            print("\n[Init] 初始化 PatchGenerator ...")
        self.generator = PatchGenerator(config).to(self.device)
        # 训练阶段消融：整个训练过程中该路条件始终为零（实验三）
        gen_mod = self.generator
        gen_mod._exp_ablate_image = bool(getattr(config, 'ablate_image', False))
        gen_mod._exp_ablate_score = bool(getattr(config, 'ablate_score', False))
        gen_mod._exp_ablate_z = bool(getattr(config, 'ablate_z', False))
        if self.is_main_process and (gen_mod._exp_ablate_image or gen_mod._exp_ablate_score or gen_mod._exp_ablate_z):
            ablate = []
            if gen_mod._exp_ablate_image: ablate.append("image")
            if gen_mod._exp_ablate_score: ablate.append("score")
            if gen_mod._exp_ablate_z: ablate.append("z")
            print(f"  [Ablation] 训练消融: {ablate}")
        if self.distributed:
            self.generator = DDP(
                self.generator,
                device_ids=[self.config.local_rank] if self.device.type == "cuda" else None,
                output_device=self.config.local_rank if self.device.type == "cuda" else None,
            )
        elif self.data_parallel:
            self.generator = DP(self.generator)
        if self.is_main_process:
            print(f"  可训练参数量: {self._generator_module().count_parameters():,}")

        if self.is_main_process:
            print("[Init] 初始化 AttentionGuidedLocator ...")
        self.locator = AttentionGuidedLocator(config).to(self.device)

        if self.is_main_process:
            print("[Init] 初始化 EfficientPatchApply ...")
        self.applier = EfficientPatchApply(config).to(self.device)
        if self.is_main_process:
            print(f"  羽化半径: {self.applier.feather_radius}")

        # ── 目标 IAA 模型（冻结） ───────────────────────────────────────────────
        if self.is_main_process:
            print("[Init] 加载目标 IAA 模型 ...")
        self.target_models = {}
        for name, path in config.target_model_paths.items():
            model = target_model_loader_fn(name, path)
            model.eval()
            for p in model.parameters():
                p.requires_grad = False
            self.target_models[name] = model.to(self.device)
            if self.is_main_process:
                print(f"  ✓ {name} 加载完成")

        # ── 损失函数 ────────────────────────────────────────────────────────────
        if self.is_main_process:
            print("[Init] 初始化损失函数 ...")
        self.attack_loss_fn = AttackLoss(
            mode=config.attack_mode,
            asr_threshold=float(getattr(config, "asr_threshold", 1.0)),
        )
        _wc = float(getattr(config, "nat_weight_color", 0.4))
        _ws = float(getattr(config, "nat_weight_smooth", 0.3))
        _wx = float(getattr(config, "nat_weight_context", 0.3))
        self.natural_loss_fn    = NaturalnessLoss(
            w_color=_wc, w_smooth=_ws, w_context=_wx)
        self.perceptual_loss_fn = PerceptualLoss().to(self.device)
        self.diversity_reg      = DiversityRegularizer()

        self.lambda_nat  = config.lambda_nat
        self.lambda_perc = config.lambda_perc
        self.lambda_div  = config.lambda_div
        if self.is_main_process:
            print(
                f"  λ_nat={self.lambda_nat}  λ_perc={self.lambda_perc}  λ_div={self.lambda_div}  "
                f"L_nat 内权重 color/smooth/ctx={_wc}/{_ws}/{_wx}"
            )

        # ── 优化器 ──────────────────────────────────────────────────────────────
        self.optimizer_G = torch.optim.Adam(
            self.generator.parameters(),
            lr=config.lr_generator, betas=(0.5, 0.999), weight_decay=1e-5
        )
        self.scheduler_G = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer_G, T_0=config.T_0, T_mult=2
        )
        if self.is_main_process:
            print(f"[Init] 优化器: Adam  lr={config.lr_generator}  T_0={config.T_0}")

        # ── TensorBoard ─────────────────────────────────────────────────────────
        os.makedirs(config.log_dir,  exist_ok=True)
        os.makedirs(config.save_dir, exist_ok=True)
        self.writer = SummaryWriter(config.log_dir) if self.is_main_process else None
        if self.is_main_process:
            print(f"[Init] TensorBoard 日志目录: {config.log_dir}")

        # 监控控制参数（支持 config 不含时的默认值）
        self.log_every_epoch  = getattr(config, 'log_every_epoch',  1)
        self.verbose_steps    = set(getattr(config, 'verbose_steps',  [0]))
        self.grad_check_every = getattr(config, 'grad_check_every', 100)

        # 多目标 attack 平衡策略（在 target_models 加载之后解析）
        self._attack_balance_strategy = self._resolve_attack_balance_strategy()
        self._atk_loss_ema: dict[str, float] = {
            name: 1.0 for name in self.target_models.keys()
        }
        self._atk_ema_decay = float(
            getattr(config, "attack_loss_ema_decay", 0.99)
        )
        self._atk_ema_min_share = float(
            getattr(config, "attack_loss_ema_min_share", 0.0) or 0.0
        )
        self._attack_uses_pred_clean = str(config.attack_mode).lower().startswith(
            "asr_"
        )
        raw_hw = getattr(config, "attack_loss_head_weights", None) or {}
        self._attack_head_weights: dict[str, float] = {
            name: float(raw_hw.get(name, 1.0)) for name in self.target_models.keys()
        }
        self._best_val_score = 0.0
        self._val_best_metric = (
            getattr(config, "val_best_metric", None) or "primary_asr"
        )
        self._val_best_metric = str(self._val_best_metric).strip().lower()
        if self.is_main_process:
            print(
                f"  attack 平衡策略: {self._attack_balance_strategy}  "
                f"(balance_attack_loss={getattr(config, 'balance_attack_loss', False)})"
            )
            if (
                self._attack_balance_strategy == "ema_inverse"
                and self._atk_ema_min_share > 0.0
            ):
                print(
                    f"  ema_inverse 每头权重下限 attack_loss_ema_min_share={self._atk_ema_min_share}"
                )
            print(f"  验证选优指标 val_best_metric={self._val_best_metric!r}")
            if any(abs(self._attack_head_weights[n] - 1.0) > 1e-6 for n in self._attack_head_weights):
                print(f"  attack 各头固定权重: {self._attack_head_weights}")

        if self.is_main_process:
            print("\n[Init] 初始化完成！开始训练...\n")

    def _resolve_attack_balance_strategy(self) -> str:
        bal = bool(getattr(self.config, "balance_attack_loss", False))
        s = getattr(self.config, "attack_loss_balance_strategy", None)
        if s is not None and str(s).strip() != "":
            return str(s).strip().lower()
        return "ema_inverse" if bal else "none"

    def _val_selection_score(self, m: dict) -> float:
        """用于保存 checkpoint_best；m 为已按 batch 平均后的验证指标 dict。"""
        mode = self._val_best_metric
        if mode in ("primary", "primary_asr", "main", ""):
            return float(m.get("asr", 0.0))
        names = list(self.target_models.keys())
        if mode in ("min_val_asr", "min_asr"):
            ars = [float(m.get(f"{n}_asr", 0.0)) for n in names]
            return min(ars) if ars else 0.0
        if mode in ("weighted_val_asr", "weighted_asr"):
            wmap = getattr(self.config, "val_best_asr_weights", None) or {}
            if not wmap:
                ars = [float(m.get(f"{n}_asr", 0.0)) for n in names]
                return sum(ars) / len(ars) if ars else 0.0
            s, tw = 0.0, 0.0
            for n in names:
                w = float(wmap.get(n, 0.0))
                if w <= 0.0:
                    continue
                s += w * float(m.get(f"{n}_asr", 0.0))
                tw += w
            return s / tw if tw > 0 else 0.0
        return float(m.get("asr", 0.0))

    def _combine_attack_losses(
        self, atk_losses: list[torch.Tensor], atk_names: list[str]
    ) -> torch.Tensor:
        """将各 surrogate 的 attack loss 合并为标量（可反传）。"""
        if len(atk_losses) == 1:
            return atk_losses[0]
        strat = self._attack_balance_strategy
        if strat in ("none", "mean"):
            return sum(atk_losses) / len(atk_losses)
        if strat == "inverse_abs":
            mags = torch.stack(
                [x.detach().abs().clamp(min=1e-8) for x in atk_losses]
            )
            return sum(
                li / mi for li, mi in zip(atk_losses, mags)
            ) / len(atk_losses)
        if strat == "ema_inverse":
            # 权重来自 **上一批及以前** 的 EMA，避免与本 batch 的 li 瞬时耦合
            w_list = []
            for n in atk_names:
                denom = float(self._atk_loss_ema.get(n, 1.0)) + 1e-8
                w_list.append(1.0 / denom)
            n_h = len(w_list)
            s_w = sum(w_list) + 1e-8
            w_list = [w / s_w for w in w_list]
            ms = self._atk_ema_min_share
            if ms > 0.0 and n_h > 0:
                cap = 1.0 / float(n_h)
                ms_eff = min(ms, cap * (1.0 - 1e-6))
                w_list = [max(w, ms_eff) for w in w_list]
                s2 = sum(w_list) + 1e-8
                w_list = [w / s2 for w in w_list]
            ws = [
                torch.tensor(w, device=self.device, dtype=atk_losses[0].dtype)
                for w in w_list
            ]
            return sum(w * li for w, li in zip(ws, atk_losses))
        raise ValueError(f"未知 attack_loss_balance_strategy: {strat!r}")

    def _update_atk_loss_ema(
        self, atk_raw_losses: list[torch.Tensor], atk_names: list[str]
    ) -> None:
        """EMA 必须用各头未加权 raw loss，否则 head_weights 会放大 EMA、ema_inverse 反而压低该头。"""
        if self._attack_balance_strategy != "ema_inverse":
            return
        dec = self._atk_ema_decay
        with torch.no_grad():
            for n, li in zip(atk_names, atk_raw_losses):
                v = float(li.detach().abs().clamp(min=1e-8).item())
                self._atk_loss_ema[n] = dec * self._atk_loss_ema[n] + (1.0 - dec) * v
        self._sync_atk_loss_ema_across_ranks()

    def _sync_atk_loss_ema_across_ranks(self) -> None:
        """DDP 下各卡数据不同，对 EMA 做 all_reduce 均值，保证权重一致。"""
        if not self.distributed or self._attack_balance_strategy != "ema_inverse":
            return
        names = sorted(self._atk_loss_ema.keys())
        if not names:
            return
        t = torch.tensor(
            [self._atk_loss_ema[n] for n in names],
            device=self.device,
            dtype=torch.float64,
        )
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t = t / float(self.world_size)
        for i, n in enumerate(names):
            self._atk_loss_ema[n] = float(t[i].item())

    def _generator_module(self):
        return self.generator.module if isinstance(self.generator, (DDP, DP)) else self.generator

    def _ddp_reduce_sum(self, value: float) -> float:
        if not self.distributed:
            return float(value)
        t = torch.tensor(float(value), device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return float(t.item())

    def _locations_for_batch(
        self,
        B: int,
        direction: torch.Tensor,
        img_ids,
        attention_cache: Optional[dict],
    ) -> Tuple[torch.Tensor, str]:
        """
        训练/验证共用：有缓存且 batch 内 img_id 齐全时用注意力引导，否则与训练一致用随机格点。
        """
        if attention_cache is not None and img_ids is not None:
            try:
                attn = torch.stack(
                    [attention_cache[iid] for iid in img_ids]
                ).to(self.device)
                loc = self.locator.forward_inference(attn, direction)
                return loc, "attention_guided"
            except KeyError:
                pass
        loc = self.locator.forward_train(B, self.device)
        return loc, "fixed_random"

    # ──────────────────────────────────────────────────────────────────────────
    # 训练一个 epoch
    # ──────────────────────────────────────────────────────────────────────────
    def train_epoch(self, dataloader, epoch: int, attention_cache: Optional[dict] = None) -> dict:
        self.generator.train()
        epoch_metrics = defaultdict(float)
        epoch_start   = time.perf_counter()

        for batch_idx, batch in enumerate(dataloader):
            if len(batch) == 3:
                images, scores, img_ids = batch
            else:
                images, scores = batch
                img_ids = None
            images = images.to(self.device)   # (B, 3, 224, 224)
            scores = scores.to(self.device)   # (B,)
            B = images.size(0)

            verbose = self.is_main_process and (batch_idx in self.verbose_steps)

            # ── STEP 1: 数据批次 ────────────────────────────────────────────
            TIMER.start("step1_data")
            if verbose:
                check_batch(images, scores, batch_idx, epoch)
            TIMER.end("step1_data")

            # ── STEP 2: 确定攻击目标 ─────────────────────────────────────────
            TIMER.start("step2_targets")
            direction, target_scores = self._determine_targets(scores)
            if verbose:
                check_attack_targets(direction, target_scores, scores)
            TIMER.end("step2_targets")

            # ── STEP 3: 生成补丁 ─────────────────────────────────────────────
            TIMER.start("step3_generate")
            z = torch.randn(B, self.config.z_dim, device=self.device)
            target_score_norm = (target_scores / 10.0).unsqueeze(1)
            patches = self.generator(images, z, target_score_norm, direction)
            if verbose:
                check_patch_generation(patches)
            TIMER.end("step3_generate")

            # ── STEP 4: 位置选择（与验证一致：有注意力缓存则引导，否则随机）────────
            TIMER.start("step4_location")
            locations, _loc_mode = self._locations_for_batch(
                B, direction, img_ids, attention_cache
            )
            locations = clamp_location(locations, self.config.img_size,
                                       self.config.patch_h, self.config.patch_w)
            if verbose:
                check_location_selection(locations,
                                         self.config.img_size,
                                         self.config.patch_h,
                                         self.config.patch_w,
                                         mode=_loc_mode)
            TIMER.end("step4_location")

            # ── STEP 5: 应用补丁 ─────────────────────────────────────────────
            TIMER.start("step5_apply")
            adv_images, masks = self.applier(images, patches, locations)
            if verbose:
                check_patch_application(images, adv_images, masks,
                                       self.config.patch_h, self.config.patch_w)
            TIMER.end("step5_apply")

            # ── STEP 6: 计算损失 ─────────────────────────────────────────────
            TIMER.start("step6_loss")
            total_loss = torch.tensor(0.0, device=self.device)

            # 攻击损失（多模型集合）；各头可先乘固定权重再参与平衡/合并（日志仍记未加权 raw）
            atk_raw_tensors: list[torch.Tensor] = []
            atk_losses: list[torch.Tensor] = []
            atk_names: list[str] = []
            for model_name, model in self.target_models.items():
                pred = self._model_predict(model, adv_images)
                if self._attack_uses_pred_clean:
                    pred_clean = self._model_predict(model, images)
                    li = self.attack_loss_fn(
                        pred, scores, target_scores, direction, pred_clean=pred_clean
                    )
                else:
                    li = self.attack_loss_fn(pred, scores, target_scores, direction)
                atk_raw_tensors.append(li)
                atk_names.append(model_name)
                wf = float(self._attack_head_weights.get(model_name, 1.0))
                atk_losses.append(li * wf)
            loss_atk = self._combine_attack_losses(atk_losses, atk_names)
            total_loss = total_loss + loss_atk

            # 自然度损失
            loss_nat = self.natural_loss_fn(images, adv_images, patches, masks)
            total_loss = total_loss + self.lambda_nat * loss_nat

            # 感知损失
            loss_perc = self.perceptual_loss_fn(images, adv_images, masks)
            total_loss = total_loss + self.lambda_perc * loss_perc

            # 多样性正则（每 diversity_every 步执行一次）
            if batch_idx % self.config.diversity_every == 0:
                loss_div = self.diversity_reg(
                    self._generator_module(), images, target_score_norm, direction)
                total_loss = total_loss + self.lambda_div * loss_div
            else:
                loss_div = torch.tensor(0.0, device=self.device)

            if verbose:
                check_losses(
                    loss_atk.item(), loss_nat.item(),
                    loss_perc.item(), loss_div.item(),
                    total_loss.item(),
                    self.lambda_nat, self.lambda_perc, self.lambda_div
                )
            TIMER.end("step6_loss")

            # ── STEP 7: 反向传播 + 更新 ──────────────────────────────────────
            TIMER.start("step7_backward")
            self.optimizer_G.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.generator.parameters(), max_norm=self.config.grad_clip)
            self.optimizer_G.step()
            TIMER.end("step7_backward")

            self._update_atk_loss_ema(atk_raw_tensors, atk_names)

            # ── STEP 8: 梯度检查（每 grad_check_every 步）──────────────────
            if self.is_main_process and batch_idx % self.grad_check_every == 0:
                check_gradients(self.generator, "generator", top_n=5)

            # ── STEP 9: 计算并累积指标 ───────────────────────────────────────
            with torch.no_grad():
                primary_name  = list(self.target_models.keys())[0]
                primary_model = self.target_models[primary_name]
                pred_clean_p  = self._model_predict(primary_model, images)
                pred_primary  = self._model_predict(primary_model, adv_images)

                if verbose:
                    check_model_scores(
                        pred_primary,
                        pred_clean_p,
                        target_scores,
                        direction,
                        model_name=primary_name,
                        human_scores=scores,
                    )

                # 与 exp01 一致：相对净图模型预测的位移与 ASR
                score_shift = (pred_primary - pred_clean_p).mean().item()
                asr = self._compute_asr(pred_primary, pred_clean_p, direction)

            epoch_metrics['loss_total']  += total_loss.item()
            epoch_metrics['loss_atk']    += loss_atk.item()
            epoch_metrics['loss_nat']    += loss_nat.item()
            epoch_metrics['loss_perc']   += loss_perc.item()
            epoch_metrics['loss_div']    += loss_div.item()
            epoch_metrics['score_shift'] += score_shift
            epoch_metrics['asr']         += asr
            epoch_metrics['count']       += 1
            for _n, _li in zip(atk_names, atk_raw_tensors):
                epoch_metrics[f'atk_raw_{_n}'] += float(_li.detach().item())
            if batch_idx % self.config.diversity_every == 0:
                epoch_metrics['loss_div_active_sum'] += float(loss_div.detach().item())
                epoch_metrics['loss_div_n'] += 1.0

            # ── 每 50 个 batch 打印简短进度 ──────────────────────────────────
            if self.is_main_process and batch_idx % 50 == 0:
                lr_now = self.optimizer_G.param_groups[0]['lr']
                atk_parts = " ".join(
                    f"{nm}={float(li.detach().item()):.3f}"
                    for nm, li in zip(atk_names, atk_raw_tensors)
                )
                print(f"  [Epoch {epoch}  Batch {batch_idx:>4d}]  "
                      f"loss={total_loss.item():.4f}  "
                      f"atk*={loss_atk.item():.4f}  ({atk_parts})  "
                      f"nat={loss_nat.item():.4f}  perc={loss_perc.item():.4f}  "
                      f"div={loss_div.item():.4f}  "
                      f"shift={score_shift:+.3f}  ASR={asr:.2%}  lr={lr_now:.2e}")

        self.scheduler_G.step()

        # epoch 平均
        # DDP: 先做全局求和，再按全局样本批次数取平均
        if self.distributed:
            for k in list(epoch_metrics.keys()):
                epoch_metrics[k] = self._ddp_reduce_sum(epoch_metrics[k])

        n = epoch_metrics['count']
        div_sum = float(epoch_metrics.pop('loss_div_active_sum', 0.0))
        div_n = float(epoch_metrics.pop('loss_div_n', 0.0))

        for k in list(epoch_metrics.keys()):
            if k != 'count':
                epoch_metrics[k] /= n
                if self.writer is not None:
                    self.writer.add_scalar(f'train/{k}', epoch_metrics[k], epoch)

        if div_n > 0:
            epoch_metrics['loss_div_on_step'] = div_sum / div_n
        else:
            epoch_metrics['loss_div_on_step'] = 0.0
        if self.writer is not None:
            self.writer.add_scalar(
                'train/loss_div_on_step', epoch_metrics['loss_div_on_step'], epoch
            )

        if self.writer is not None and self._attack_balance_strategy == "ema_inverse":
            for nm, em in self._atk_loss_ema.items():
                self.writer.add_scalar(f'train/atk_ema/{nm}', float(em), epoch)

        elapsed = time.perf_counter() - epoch_start

        # ── epoch 级别汇总（每 log_every_epoch 个 epoch 打印）────────────────
        if self.is_main_process and epoch % self.log_every_epoch == 0:
            summary = dict(epoch_metrics)
            if self._attack_balance_strategy == "ema_inverse":
                for nm, em in self._atk_loss_ema.items():
                    summary[f"atk_ema_{nm}"] = float(em)
            print_epoch_summary(
                epoch, self.config.num_epochs, summary, elapsed, phase="train"
            )

        return dict(epoch_metrics)

    # ──────────────────────────────────────────────────────────────────────────
    # 验证
    # ──────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def validate(self, val_loader, epoch: int,
                 attention_cache: dict = None) -> dict:
        """
        验证集评估
        位置策略与 train_epoch 一致：有缓存且命中 img_id 时为注意力引导，否则 fixed_random。
        """
        self.generator.eval()
        metrics = defaultdict(float)

        if self.is_main_process:
            print(f"\n[Validate] Epoch {epoch} - 开始验证...")

        for images, scores, img_ids in val_loader:
            images = images.to(self.device)
            scores = scores.to(self.device)
            B = images.size(0)

            direction, target_scores = self._determine_targets(scores)
            z = torch.randn(B, self.config.z_dim, device=self.device)
            target_score_norm = (target_scores / 10.0).unsqueeze(1)
            patches = self.generator(images, z, target_score_norm, direction)

            locations, loc_mode = self._locations_for_batch(
                B, direction, img_ids, attention_cache
            )

            locations = clamp_location(locations, self.config.img_size,
                                       self.config.patch_h, self.config.patch_w)
            adv_images, masks = self.applier(images, patches, locations)

            # 每个目标模型分别统计（与 exp01：相对净图预测）
            for model_name, model in self.target_models.items():
                pred_clean = self._model_predict(model, images)
                pred = self._model_predict(model, adv_images)
                metrics[f'{model_name}_shift'] += (pred - pred_clean).mean().item()
                metrics[f'{model_name}_asr'] += self._compute_asr(
                    pred, pred_clean, direction
                )

            primary_name = list(self.target_models.keys())[0]
            pm = self.target_models[primary_name]
            pred_clean_p = self._model_predict(pm, images)
            pred_p = self._model_predict(pm, adv_images)
            metrics['score_shift'] += (pred_p - pred_clean_p).mean().item()
            metrics['asr'] += self._compute_asr(pred_p, pred_clean_p, direction)
            metrics['count']       += 1

        if self.distributed:
            for k in list(metrics.keys()):
                metrics[k] = self._ddp_reduce_sum(metrics[k])

        n = metrics['count']
        for k in list(metrics.keys()):
            if k != 'count':
                metrics[k] /= n
                if self.writer is not None:
                    self.writer.add_scalar(f'val/{k}', metrics[k], epoch)

        sel = self._val_selection_score(metrics)
        metrics["selection_score"] = sel
        if self.writer is not None:
            self.writer.add_scalar("val/selection_score", sel, epoch)

        if self.is_main_process:
            print(f"  位置策略: {loc_mode}")
            print(f"  选优分数 selection_score ({self._val_best_metric}) = {sel:.4f}")
            print_val_summary(epoch, dict(metrics))

        self.generator.train()
        return dict(metrics)

    # ──────────────────────────────────────────────────────────────────────────
    # 完整训练主循环
    # ──────────────────────────────────────────────────────────────────────────
    def train(self, train_loader, val_loader,
              attention_cache: dict = None, start_epoch: int = 1):
        """
        训练主循环

        监控节点:
          - 每 batch: 简短进度 + verbose_steps 批次详细监控
          - 每 epoch: epoch 汇总打印 + TensorBoard 写入
          - 每 val_every epoch: 验证集评估
          - 每 save_every epoch: 保存 checkpoint

        Args:
            start_epoch: 起始 epoch（含）；与 scripts/train.py --resume 配合，应为 checkpoint 中 epoch + 1
        """
        val_every  = getattr(self.config, 'val_every',  2)
        save_every = getattr(self.config, 'save_every', 5)

        start_epoch = max(1, int(start_epoch))
        if start_epoch > self.config.num_epochs:
            if self.is_main_process:
                print(
                    f"[Warn] start_epoch={start_epoch} > num_epochs={self.config.num_epochs}，不执行训练。"
                )
            return

        if self.is_main_process:
            print(f"\n{'='*70}")
            print(
                f"  开始训练  epoch {start_epoch} → {self.config.num_epochs} "
                f"（共 {self.config.num_epochs - start_epoch + 1} 个 epoch）"
            )
            print(f"  验证间隔={val_every}  保存间隔={save_every}")
            print(f"{'='*70}\n")

        for epoch in range(start_epoch, self.config.num_epochs + 1):
            if hasattr(train_loader, "sampler") and hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)
            phase = self._get_phase(epoch)
            if self.is_main_process:
                print(f"\n{'─'*50}")
                print(f"  Epoch {epoch}/{self.config.num_epochs}  Phase: {phase.upper()}")
                print(f"{'─'*50}")

            # Warmup 阶段学习率调整
            if phase == 'warmup':
                warmup_factor = min(1.0, epoch / self.config.warmup_epochs)
                for pg in self.optimizer_G.param_groups:
                    pg['lr'] = self.config.lr_generator * warmup_factor
                if self.is_main_process:
                    print(f"  [Warmup] lr={self.optimizer_G.param_groups[0]['lr']:.2e}")
            else:
                fj = float(getattr(self.config, "first_joint_lr_scale", 1.0) or 1.0)
                we = int(getattr(self.config, "warmup_epochs", 0) or 0)
                if fj > 0 and abs(fj - 1.0) > 1e-12 and we > 0 and epoch == we + 1:
                    for pg in self.optimizer_G.param_groups:
                        pg["lr"] = float(pg["lr"]) * fj
                    if self.is_main_process:
                        print(
                            f"  [Joint-enter] lr *= {fj:.4f} → "
                            f"{self.optimizer_G.param_groups[0]['lr']:.2e}"
                        )

            # 训练
            train_metrics = self.train_epoch(
                train_loader, epoch, attention_cache=attention_cache
            )

            # 验证
            if epoch % val_every == 0:
                val_metrics = self.validate(val_loader, epoch, attention_cache)
                sel = float(val_metrics.get("selection_score", 0.0))
                if sel > self._best_val_score:
                    self._best_val_score = sel
                    if self.is_main_process:
                        self.save_checkpoint(epoch, tag="best")
                        print(
                            f"  ★ 新最佳选优分数: {self._best_val_score:.4f}  "
                            f"({self._val_best_metric})  "
                            f"主模型 asr={val_metrics.get('asr', 0.0):.4f}  "
                            f"→ checkpoint_best.pth"
                        )

            # 定期保存
            if self.is_main_process and epoch % save_every == 0:
                self.save_checkpoint(epoch, tag=f'epoch{epoch}')

        # 训练结束
        if self.is_main_process:
            print(f"\n{'='*70}")
            print(
                f"  训练完成！最佳选优分数 = {self._best_val_score:.4f}  "
                f"({self._val_best_metric})"
            )
            print(f"{'='*70}")
            TIMER.report()
        if self.writer is not None:
            self.writer.close()

    # ──────────────────────────────────────────────────────────────────────────
    # 辅助方法
    # ──────────────────────────────────────────────────────────────────────────
    def _determine_targets(self, scores: torch.Tensor):
        """
        根据 attack_mode 确定攻击方向和目标分数

        Returns:
            direction:     (B,) long tensor  0=up, 1=down
            target_scores: (B,) float tensor
        """
        B = scores.size(0)
        mode = self.config.attack_mode
        if mode in ("up", "asr_up"):
            direction     = torch.zeros(B, dtype=torch.long, device=self.device)
            target_scores = torch.full_like(scores, self.config.target_up_score)
        elif mode in ("down", "asr_down"):
            direction     = torch.ones(B, dtype=torch.long, device=self.device)
            target_scores = torch.full_like(scores, self.config.target_down_score)
        else:  # both / asr_both：随机混合（target 仍供生成器条件化）
            direction     = torch.randint(0, 2, (B,), device=self.device)
            target_scores = torch.where(
                direction == 0,
                torch.full_like(scores, self.config.target_up_score),
                torch.full_like(scores, self.config.target_down_score)
            )
        return direction, target_scores

    def _model_predict(self, model: nn.Module,
                        images: torch.Tensor) -> torch.Tensor:
        """
        统一的模型推理接口
        处理 NIMA（输出 10 维分布）和其他模型（输出标量）
        """
        output = model(images)
        if output.dim() > 1 and output.size(1) == 10:
            # NIMA: 加权均值 E[score] = Σ i * p_i
            weights = torch.arange(1, 11, device=output.device).float()
            return (output * weights).sum(dim=1)
        return output.squeeze()

    def _compute_asr(
        self,
        pred_adv: torch.Tensor,
        pred_clean: torch.Tensor,
        direction: torch.Tensor,
    ) -> float:
        """攻击成功率：与 exp01 一致，相对净图模型预测 pred_clean 的位移 ≥ threshold。"""
        thr = self.config.asr_threshold
        up_ok = (direction == 0) & ((pred_adv - pred_clean) >= thr)
        down_ok = (direction == 1) & ((pred_clean - pred_adv) >= thr)
        return (up_ok | down_ok).float().mean().item()

    def _get_phase(self, epoch: int) -> str:
        if epoch <= self.config.warmup_epochs:
            return 'warmup'
        refine_start = self.config.num_epochs - getattr(self.config, 'refine_epochs', 10)
        if epoch > refine_start:
            return 'refine'
        return 'joint'

    def save_checkpoint(self, epoch: int, tag: str = 'latest'):
        ckpt = {
            'epoch':       epoch,
            'generator':   self._generator_module().state_dict(),
            'optimizer_G': self.optimizer_G.state_dict(),
            'scheduler_G': self.scheduler_G.state_dict(),
            'atk_loss_ema': dict(self._atk_loss_ema),
            'attack_balance_strategy': self._attack_balance_strategy,
            'best_val_score': float(getattr(self, '_best_val_score', 0.0)),
        }
        path = os.path.join(self.config.save_dir, f'checkpoint_{tag}.pth')
        torch.save(ckpt, path)
        print(f"  [Checkpoint] 已保存 → {path}")

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self._generator_module().load_state_dict(ckpt['generator'])
        self.optimizer_G.load_state_dict(ckpt['optimizer_G'])
        self.scheduler_G.load_state_dict(ckpt['scheduler_G'])
        ema = ckpt.get('atk_loss_ema')
        if isinstance(ema, dict):
            for k in self._atk_loss_ema.keys():
                if k in ema:
                    self._atk_loss_ema[k] = float(ema[k])
        if "best_val_score" in ckpt:
            self._best_val_score = float(ckpt["best_val_score"])
        if self.is_main_process:
            print(
                f"  [Checkpoint] 已加载 ← {path}  (epoch={ckpt['epoch']}, "
                f"best_val_score={getattr(self, '_best_val_score', 0.0):.4f})"
            )
        return ckpt['epoch']
