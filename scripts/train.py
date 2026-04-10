"""
训练入口脚本
用法:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/default.yaml --resume checkpoints/checkpoint_epoch10.pth

双卡 DDP（推荐，全局 batch = YAML 中 batch_size × GPU 数）:
    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/train.py --config configs/ensemble_all.yaml
"""
import argparse
import atexit
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch
import torch.distributed as dist
# 将项目根目录加入 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trainers.aespatch_trainer import AesPatchTrainer
from data.ava_dataset import build_ava_dataloaders
from models.location_selector import AttentionGuidedLocator
from utils import monitor as _monitor
from utils.config_load import load_config, load_target_model


# ─── 主函数 ──────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description='AesPatch 训练脚本')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='配置文件路径')
    parser.add_argument('--resume', type=str, default=None,
                        help='从此 checkpoint 继续训练')
    parser.add_argument('--precompute_attn', action='store_true',
                        help='在训练前预计算注意力图缓存')
    parser.add_argument('--ablate', type=str, default=None, choices=['image', 'score', 'z'],
                        help='训练阶段消融：去掉图像/分数/z 条件（保存到独立 save_dir/log_dir）')
    parser.add_argument('--seed', type=int, default=None,
                        help='随机种子（覆盖 config 中的值）')
    parser.add_argument('--no-console-log', action='store_true',
                        help='不写入 train_console.log，仅终端输出')
    parser.add_argument('--console-log', type=str, default=None,
                        help='覆盖配置文件中的 console_log 路径')
    return parser.parse_args()


def setup_distributed(config):
    """
    torchrun 环境初始化:
      - 读取 RANK/WORLD_SIZE/LOCAL_RANK
      - world_size > 1 时初始化进程组
      - 自动将 device 绑定到 local_rank
    """
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    want_cuda = str(getattr(config, "device", "cuda:0")).startswith("cuda")

    if distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            config.device = f"cuda:{local_rank}"

    config.rank = rank
    config.world_size = world_size
    config.local_rank = local_rank
    config.distributed = distributed
    # 非 torchrun 模式下的自动多卡：检测到多张可见 GPU 时启用 DataParallel
    config.data_parallel = (not distributed) and want_cuda and torch.cuda.is_available() and (torch.cuda.device_count() > 1)
    config.is_main_process = (rank == 0)
    return config


def cleanup_distributed(config):
    if getattr(config, "distributed", False) and dist.is_initialized():
        dist.destroy_process_group()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    print(f"[Seed] 随机种子已设置: {seed}")


class _TeeStdout:
    """同时写入终端与日志文件（支持 fileno 供 tqdm 等使用）"""

    def __init__(self, terminal, log_fp):
        self._terminal = terminal
        self._log = log_fp

    def write(self, s):
        self._terminal.write(s)
        self._terminal.flush()
        self._log.write(s)
        self._log.flush()

    def flush(self):
        self._terminal.flush()
        self._log.flush()

    def fileno(self):
        return self._terminal.fileno()

    def isatty(self):
        return self._terminal.isatty()


def _setup_console_log(config, args):
    """
    根据 --no-console-log / --console-log 启用双写。
    默认在 log_dir 下按当前时间生成独立日志文件，例如:
      logs/aespatch_v1/train_console_20260318-123045.log
    """
    if getattr(args, "no_console_log", False):
        _monitor.set_gradient_log_path(None)
        return None

    # 基础路径：项目根目录
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 命令行覆盖优先
    path = getattr(args, "console_log", None)
    if path:
        path = path if os.path.isabs(path) else os.path.join(root, path)
    else:
        # 使用 log_dir 作为目录，根据时间戳生成新文件名
        log_dir = getattr(config, "log_dir", "logs")
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = os.path.join(root, log_dir, f"train_console_{ts}.log")

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fp = open(path, "a", encoding="utf-8")
    fp.write(
        f"\n{'=' * 60}\n[{datetime.now().isoformat()}] 训练会话开始\n{'=' * 60}\n"
    )
    fp.flush()
    sys.stdout = _TeeStdout(sys.__stdout__, fp)

    def _restore():
        sys.stdout = sys.__stdout__
        try:
            fp.close()
        except Exception:
            pass

    atexit.register(_restore)
    _monitor.set_gradient_log_path(path)
    print(f"[Log] 终端输出已同步写入: {path}（梯度检查仅写入此文件）")
    return fp


def main():
    args = parse_args()
    config = load_config(args.config)
    config = setup_distributed(config)

    if config.is_main_process:
        _setup_console_log(config, args)
    else:
        _monitor.set_gradient_log_path(None)

    # ── 加载配置 ───────────────────────────────────────────────────────────────
    if config.is_main_process:
        print(f"\n[Config] 加载配置文件: {args.config}")
        if config.distributed:
            print(f"[DDP] rank={config.rank} local_rank={config.local_rank} world_size={config.world_size}")
        elif getattr(config, "data_parallel", False):
            print(f"[DP] 自动启用 DataParallel, gpu_count={torch.cuda.device_count()}")

    if args.seed is not None:
        config.seed = args.seed
    set_seed(config.seed + int(config.rank))

    # ── 训练阶段消融（实验三）────────────────────────────────────────────────
    if args.ablate:
        config.ablate_image = (args.ablate == 'image')
        config.ablate_score = (args.ablate == 'score')
        config.ablate_z = (args.ablate == 'z')
        # 消融模型保存到独立目录
        base_save = getattr(config, 'save_dir', 'checkpoints')
        root_save = os.path.dirname(base_save) or base_save  # checkpoints/ablation_no_*
        config.save_dir = os.path.join(root_save, f"ablation_no_{args.ablate}")
        base_log = getattr(config, 'log_dir', 'logs')
        root_log = os.path.dirname(base_log) or base_log
        config.log_dir = os.path.join(root_log, f"ablation_no_{args.ablate}")
        if config.is_main_process:
            print(f"\n[Ablation] 训练阶段消融: no_{args.ablate}")
            print(f"  save_dir = {config.save_dir}")
    else:
        config.ablate_image = False
        config.ablate_score = False
        config.ablate_z = False

    # ── 打印关键配置 ───────────────────────────────────────────────────────────
    if config.is_main_process:
        print("\n[Config] 关键参数:")
        for k in ['device', 'img_size', 'patch_h', 'patch_w', 'area_ratio',
                  'attack_mode', 'target_up_score', 'target_down_score',
                  'batch_size', 'num_epochs', 'lr_generator',
                  'lambda_nat', 'lambda_perc', 'lambda_div',
                  'nat_weight_color', 'nat_weight_smooth', 'nat_weight_context',
                  'balance_attack_loss', 'attack_loss_balance_strategy', 'attack_loss_ema_decay',
                  'val_best_metric', 'attack_loss_head_weights', 'val_best_asr_weights']:
            if hasattr(config, k):
                print(f"  {k:<25} = {getattr(config, k)}")
        tm = getattr(config, 'target_model_paths', {}) or {}
        print(f"  {'target_models':<25} = {list(tm.keys())}")
        print(f"  {'parallel_mode':<25} = {'ddp' if config.distributed else ('dataparallel' if getattr(config, 'data_parallel', False) else 'single')}")

    # ── 构建 DataLoader ────────────────────────────────────────────────────────
    if config.is_main_process:
        print("\n[Data] 构建 DataLoader ...")
    train_loader, val_loader, test_loader = build_ava_dataloaders(config)
    if config.is_main_process:
        print(f"  train: {len(train_loader)} batches  "
              f"val: {len(val_loader)} batches  "
              f"test: {len(test_loader)} batches")

    # ── 初始化训练器 ───────────────────────────────────────────────────────────
    trainer = AesPatchTrainer(config, load_target_model)

    # ── 注意力图缓存（与项目根拼接相对路径；存在则自动加载，训练/验证位置策略一致）──
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _cache_rel = getattr(config, "attention_cache_path", "cache/attention_maps.pt")
    cache_path = _cache_rel if os.path.isabs(_cache_rel) else os.path.join(
        project_root, _cache_rel
    )

    attention_cache = None
    if args.precompute_attn:
        if config.is_main_process and os.path.isfile(cache_path):
            print(f"\n[Attn] 加载已有注意力图缓存: {cache_path}")
            attention_cache = torch.load(cache_path, map_location="cpu")
            print(f"  共 {len(attention_cache)} 张")
        elif config.is_main_process:
            print(
                f"\n[Attn] 预计算 train+val 注意力图（与训练共用）→ {cache_path}"
            )
            primary_model = trainer.target_models[list(trainer.target_models.keys())[0]]
            device = torch.device(config.device)
            attention_cache = AttentionGuidedLocator.precompute_attention_maps(
                primary_model, [train_loader, val_loader], device, cache_path
            )
        if config.distributed:
            obj_list = [attention_cache]
            dist.broadcast_object_list(obj_list, src=0)
            attention_cache = obj_list[0]
    elif os.path.isfile(cache_path):
        if config.is_main_process:
            print(
                f"\n[Attn] 检测到缓存，自动加载（训练与验证均优先用注意力位置）: {cache_path}"
            )
            attention_cache = torch.load(cache_path, map_location="cpu")
            print(f"  共 {len(attention_cache)} 张")
        if config.distributed:
            obj_list = [attention_cache]
            dist.broadcast_object_list(obj_list, src=0)
            attention_cache = obj_list[0]

    # ── 可选: 从 checkpoint 恢复 ───────────────────────────────────────────────
    start_epoch = 1
    if args.resume:
        start_epoch = trainer.load_checkpoint(args.resume) + 1
        if config.is_main_process:
            print(f"[Resume] 从 epoch {start_epoch} 开始继续训练")

    # ── 开始训练 ───────────────────────────────────────────────────────────────
    trainer.train(train_loader, val_loader, attention_cache, start_epoch=start_epoch)
    cleanup_distributed(config)


if __name__ == '__main__':
    main()
