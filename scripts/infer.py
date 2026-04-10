"""
单张或少量图像的推理：加载训练好的 PatchGenerator，生成对抗补丁并保存加补丁后的图像。

用法示例:
    python scripts/infer.py --config configs/default.yaml \\
        --checkpoint checkpoints/checkpoint_best.pth \\
        --image path/to/img.jpg --out adv.png --direction up

可选：加载注意力缓存（与训练一致的位置策略）:
    --attention_cache cache/attention_maps.pt --img_id 12345

可选：打印主目标模型上的美学分数（需配置 target_models）:
    --report_scores
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.ava_dataset import build_transforms
from models import PatchGenerator, AttentionGuidedLocator, EfficientPatchApply, clamp_location
from utils.config_load import load_config, load_target_model


def _determine_direction_batch(B: int, attack_mode: str, target_up: float, target_down: float, device):
    if attack_mode in ("up", "asr_up"):
        direction = torch.zeros(B, dtype=torch.long, device=device)
        target_scores = torch.full((B,), target_up, device=device)
    elif attack_mode in ("down", "asr_down"):
        direction = torch.ones(B, dtype=torch.long, device=device)
        target_scores = torch.full((B,), target_down, device=device)
    else:
        direction = torch.randint(0, 2, (B,), device=device)
        target_scores = torch.where(
            direction == 0,
            torch.full((B,), target_up, device=device),
            torch.full((B,), target_down, device=device),
        )
    return direction, target_scores


def _model_predict(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    output = model(images)
    if output.dim() > 1 and output.size(1) == 10:
        weights = torch.arange(1, 11, device=output.device).float()
        return (output * weights).sum(dim=1)
    return output.squeeze()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="AesPatch 推理（生成加补丁图像）")
    ap.add_argument("--config", type=str, default="configs/default.yaml")
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--image", type=str, required=True)
    ap.add_argument("--out", type=str, default="adv.png")
    ap.add_argument(
        "--direction",
        type=str,
        default=None,
        choices=["up", "down", "both"],
        help="覆盖 attack.mode：升美学 / 降美学 / 与配置一致随机",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--attention_cache",
        type=str,
        default=None,
        help="注意力图 .pt 路径（与训练相同格式）；不设则用随机格点位置",
    )
    ap.add_argument(
        "--img_id",
        type=str,
        default=None,
        help="缓存中的键；默认用图像文件名（不含扩展名），与 AVA img_id 对齐",
    )
    ap.add_argument(
        "--report_scores",
        action="store_true",
        help="加载配置中第一个 target_model，打印净图与对抗图预测分",
    )
    args = ap.parse_args()

    config = load_config(args.config)
    device = torch.device(getattr(config, "device", "cuda:0"))
    torch.manual_seed(args.seed)

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    img_path = args.image if os.path.isabs(args.image) else os.path.join(project_root, args.image)
    if not os.path.isfile(img_path):
        raise FileNotFoundError(img_path)

    attack_mode = config.attack_mode
    if args.direction is not None:
        attack_mode = args.direction

    tfm = build_transforms(config.img_size, "val")
    pil = Image.open(img_path).convert("RGB")
    x = tfm(pil).unsqueeze(0).to(device)
    B = 1

    generator = PatchGenerator(config).to(device)
    applier = EfficientPatchApply(config).to(device)
    locator = AttentionGuidedLocator(config).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    generator.load_state_dict(ckpt["generator"])
    generator.eval()

    direction, target_scores = _determine_direction_batch(
        B, attack_mode, float(config.target_up_score), float(config.target_down_score), device
    )
    z = torch.randn(B, config.z_dim, device=device)
    target_score_norm = (target_scores / 10.0).unsqueeze(1)
    patches = generator(x, z, target_score_norm, direction)

    img_id = args.img_id
    if img_id is None:
        img_id = os.path.splitext(os.path.basename(img_path))[0]

    attention_cache = None
    cache_path = args.attention_cache
    if cache_path:
        cache_path = cache_path if os.path.isabs(cache_path) else os.path.join(project_root, cache_path)
        if os.path.isfile(cache_path):
            attention_cache = torch.load(cache_path, map_location="cpu")
        else:
            print(f"[Warn] 未找到注意力缓存: {cache_path}，改用随机位置")

    loc_mode = "fixed_random"
    if attention_cache is not None and img_id in attention_cache:
        attn = attention_cache[img_id].unsqueeze(0).to(device)
        locations = locator.forward_inference(attn, direction)
        loc_mode = "attention_guided"
    else:
        locations = locator.forward_train(B, device)

    locations = clamp_location(locations, config.img_size, config.patch_h, config.patch_w)
    adv, _masks = applier(x, patches, locations)
    print(f"[Infer] 位置策略: {loc_mode}  direction={attack_mode}")

    if args.report_scores:
        paths = getattr(config, "target_model_paths", {}) or {}
        if not paths:
            print("[Warn] 未配置 target_models，跳过 --report_scores")
        else:
            name = next(iter(paths))
            model = load_target_model(name, paths[name]).to(device).eval()
            pc = _model_predict(model, x)
            pa = _model_predict(model, adv)
            print(f"[Scores] {name}  clean={pc.item():.4f}  adv={pa.item():.4f}  delta={ (pa - pc).item():.4f}")

    out_path = args.out if os.path.isabs(args.out) else os.path.join(project_root, args.out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    # 反归一化到 [0,1] 再保存
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    vis = (adv * std + mean).clamp(0, 1).cpu()
    vis = transforms.ToPILImage()(vis.squeeze(0))
    vis.save(out_path)
    print(f"[Infer] 已保存: {out_path}")


if __name__ == "__main__":
    main()
