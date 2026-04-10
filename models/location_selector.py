"""
位置选择器 (AttentionGuidedLocator)

无注意力缓存: 训练与验证均用 forward_train（随机格点）。
有缓存: 训练与验证均可用 forward_inference（与 scripts/train.py 加载的缓存一致）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionGuidedLocator(nn.Module):
    """
    位置选择器

    forward_train():        随机均匀采样合法格点
    forward_inference():    离线注意力图引导（训练/验证在存在缓存时均可使用）
    """

    def __init__(self, config):
        super().__init__()
        self.patch_h   = config.patch_h
        self.patch_w   = config.patch_w
        self.img_size  = config.img_size
        # load_config 扁平化后 location.stride → config.stride
        self.stride = getattr(config, "stride", None)
        if self.stride is None:
            self.stride = getattr(config, "location_stride", 8)
        self.candidates = self._build_candidate_grid()

        print(f"[Locator] 候选位置数: {len(self.candidates)}  "
              f"(stride={self.stride}, "
              f"patch={self.patch_h}x{self.patch_w}, "
              f"img={self.img_size}x{self.img_size})")

    def _build_candidate_grid(self):
        """构建所有合法候选位置列表（不越界）"""
        candidates = []
        max_r = self.img_size - self.patch_h
        max_c = self.img_size - self.patch_w
        for r in range(0, max_r + 1, self.stride):
            for c in range(0, max_c + 1, self.stride):
                candidates.append((r, c))
        return candidates

    def forward_train(self, B: int, device: torch.device) -> torch.Tensor:
        """
        训练阶段: 随机均匀采样

        Returns:
            location: (B, 2) float tensor [r, c]
        """
        N = len(self.candidates)
        idx = torch.randint(0, N, (B,), device=device)
        cands = torch.tensor(self.candidates, dtype=torch.float, device=device)
        return cands[idx]  # (B, 2)

    def forward_inference(self, attention_map: torch.Tensor,
                           direction: torch.Tensor) -> torch.Tensor:
        """
        推理阶段: 注意力引导位置（离线预计算的注意力图）

        Score-Up  (direction=0): 选低注意力区域（避免破坏高分特征）
        Score-Down(direction=1): 选高注意力区域（干扰关键区域）

        Args:
            attention_map: (B, 1, H, W)  离线预计算的注意力图
            direction:     (B,)           0=up, 1=down
        Returns:
            location: (B, 2)
        """
        B = attention_map.size(0)
        device = attention_map.device
        N = len(self.candidates)

        candidate_scores = torch.zeros(B, N, device=device)
        for idx, (r, c) in enumerate(self.candidates):
            region = attention_map[:, 0, r:r + self.patch_h, c:c + self.patch_w]
            candidate_scores[:, idx] = region.mean(dim=[1, 2])

        mask_up   = (direction == 0).float().unsqueeze(1)
        mask_down = (direction == 1).float().unsqueeze(1)
        # up: 低注意力 → 反转；down: 高注意力 → 直接用
        adjusted = mask_down * candidate_scores + mask_up * (1.0 - candidate_scores)

        best_idx = adjusted.argmax(dim=1)  # (B,)
        cands = torch.tensor(self.candidates, dtype=torch.float, device=device)
        return cands[best_idx]  # (B, 2)

    @staticmethod
    def precompute_attention_maps(model: nn.Module,
                                   dataloader,
                                   device: torch.device,
                                   save_path: str) -> dict:
        """
        离线批量预计算 GradCAM 注意力图并缓存到磁盘

        Args:
            model:      目标 IAA 模型
            dataloader: 单个 DataLoader，或 DataLoader 列表（如 [train_loader, val_loader] 合并缓存）
            device:     计算设备
            save_path:  缓存文件路径 (.pt)

        Returns:
            attention_cache: {img_id: Tensor(1, H, W)}
        """
        import os
        attention_cache = {}
        model.eval()

        loaders = dataloader if isinstance(dataloader, (list, tuple)) else (dataloader,)
        n_batch = sum(len(ld) for ld in loaders)
        print(f"[Locator] 开始预计算注意力图，共 {len(loaders)} 个 loader / {n_batch} 个 batch...")

        batch_idx_global = 0
        for loader in loaders:
            for batch_idx, (images, _, img_ids) in enumerate(loader):
                images = images.to(device)

                features: dict = {}

                def fwd_hook(m, i, o):
                    # 避免 register_full_backward_hook：与 timm/NIMA 中 inplace ReLU 冲突会触发
                    # "BackwardHookFunctionBackward is a view ... inplace" RuntimeError
                    o.retain_grad()
                    features["f"] = o

                # 挂载到最后一个 Conv2d
                last_conv = None
                for m in model.modules():
                    if isinstance(m, nn.Conv2d):
                        last_conv = m
                assert last_conv is not None, "模型中未找到 Conv2d 层"

                fh = last_conv.register_forward_hook(fwd_hook)
                try:
                    model.zero_grad(set_to_none=True)
                    x_req = images.detach().clone().requires_grad_(True)
                    score = model(x_req)
                    if score.dim() > 1:  # NIMA: (B, 10) -> 转为标量
                        weights = torch.arange(1, 11, device=device).float()
                        score = (score * weights).sum(dim=1)
                    score.sum().backward()
                    grad_f = features["f"].grad
                    if grad_f is None:
                        raise RuntimeError("Grad-CAM: 卷积特征梯度为 None")
                    weights_cam = grad_f.mean(dim=[2, 3], keepdim=True)
                    cam = F.relu((weights_cam * features["f"]).sum(dim=1, keepdim=True))

                    B_local = cam.size(0)
                    cam_flat = cam.view(B_local, -1)
                    cam_min = cam_flat.min(1, keepdim=True)[0].view(B_local, 1, 1, 1)
                    cam_max = cam_flat.max(1, keepdim=True)[0].view(B_local, 1, 1, 1)
                    cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
                    cam = F.interpolate(
                        cam, size=images.shape[2:], mode="bilinear", align_corners=False
                    )
                finally:
                    fh.remove()

                for i, img_id in enumerate(img_ids):
                    attention_cache[img_id] = cam[i].cpu()

                batch_idx_global += 1
                if batch_idx_global % 50 == 0:
                    print(f"  已处理 {batch_idx_global}/{n_batch} batch  "
                          f"缓存图像数: {len(attention_cache)}")

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(attention_cache, save_path)
        print(f"[Locator] 注意力图已缓存至 {save_path}，共 {len(attention_cache)} 张")
        return attention_cache


def clamp_location(location: torch.Tensor,
                   img_size: int,
                   patch_h: int,
                   patch_w: int) -> torch.Tensor:
    """确保补丁位置不越界"""
    r = location[:, 0].clamp(0, img_size - patch_h)
    c = location[:, 1].clamp(0, img_size - patch_w)
    return torch.stack([r, c], dim=1)
