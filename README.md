# AesPatch（公开代码）

面向**图像美学评估（IAA）**的**受限面积对抗补丁**方法：学习补丁生成器与位置策略，在自然度等约束下操纵目标美学模型的连续分数。本仓库为论文配套公开版本，包含**训练与单图推理**所需核心实现。

## 公开范围说明

| 包含 | 不包含 |
|------|--------|
| 训练入口 `scripts/train.py` | 批量论文实验脚本、消融流水线、绘图 Notebook |
| 推理入口 `scripts/infer.py` | 实验结果 JSON、TensorBoard 原始日志 |
| 模型、损失、数据加载、配置 YAML | AVA 全量图像与 `AVA.txt`（需按说明自行下载） |
| 目标 IAA 加载逻辑（NIMA / MUSIQ / LAION / PyIQA 等） | 预训练补丁 checkpoint（需自行训练或另行发布） |

若你正在复现论文中的某一组表格或图表，请以其正文与附录中的超参、训练设置为准，并对应修改 `configs/` 下 YAML。

## 环境

建议使用 Python 3.9+ 与 PyTorch 2.x（CUDA 版本请按本机驱动选择）。

```bash
# 示例：CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

无 GPU 时可将配置中的 `device` 改为 `"cpu"`，仅适合小规模调试。

## 数据准备

1. 在 `data/AVA_dataset/` 下放置 **AVA.txt** 与图像目录（`image/` 或 `images/`），详见 [`data/AVA_dataset/README.md`](data/AVA_dataset/README.md)。
2. 配置项 `data_root` 默认指向 `data/AVA_dataset`（相对项目根目录）；代码会将相对路径解析到仓库根目录，避免工作目录不同导致找不到文件。

## 目标模型权重

在 YAML 的 `target_models` 中为每个模型配置名称与权重路径。支持类型见 `utils/config_load.py` 中 `load_target_model`（如 `NIMA_*`、`MUSIQ`、`LAION_Aesthetics`、`MUSIQ_AVA`、`TOPIQ_IAA_*` 等）。  
部分模型可使用 `auto` 或空路径由 **pyiqa** 自动下载；其余请按各模型官方说明获取 `.pth` 并在配置中填写路径。

## 训练

```bash
# 单卡
python scripts/train.py --config configs/default.yaml

# 多卡 DDP（全局 batch ≈ YAML 中 batch_size × GPU 数）
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/train.py --config configs/ensemble_all.yaml
```

常用参数：

- `--resume <checkpoint.pth>`：断点续训  
- `--precompute_attn`：预计算注意力图缓存（与配置中 `attention_cache_path` 一致）  
- `--seed <int>`：覆盖配置中的随机种子  
- `--ablate image|score|z`：训练期条件消融（输出到独立 `save_dir` / `log_dir`）  
- `--no-console-log` / `--console-log <path>`：控制台日志行为  

更多字段含义见 `configs/default.yaml` 及各实验 YAML 中的注释。

## 推理（生成加补丁图像）

```bash
python scripts/infer.py \
  --config configs/default.yaml \
  --checkpoint checkpoints/checkpoint_best.pth \
  --image path/to/img.jpg \
  --out adv.png \
  --direction up
```

可选：

- `--attention_cache cache/attention_maps.pt --img_id <与缓存键一致>`：与训练一致的注意力引导位置；不指定则使用随机格点策略。  
- `--report_scores`：在配置中第一个 `target_models` 上打印净图与对抗图预测分。

## 目录结构（核心）

```text
configs/           # 默认与论文相关超参模板
data/              # AVADataset 与 AVA 目录说明（不含大图与 AVA.txt）
losses/            # 攻击、自然度、感知与多样性等损失
models/            # 补丁生成/贴附、位置选择、目标 IAA 加载
trainers/          # 训练循环与验证逻辑
scripts/           # train.py / infer.py
utils/             # config_load（训练与推理共用）、monitor 等
```

## 引用

若本代码对你的研究有帮助，请引用论文（正式发表后可将 BibTeX 贴到此处）：

```bibtex
@article{your2026aespatch,
  title   = {Your Paper Title},
  author  = {Your Name},
  journal = {Venue},
  year    = {2026}
}
```

## 许可与免责声明

请自行在仓库根目录添加 `LICENSE`（若尚未添加）。对抗样本相关技术可能受所在地法规约束，本代码仅供学术研究使用，请勿用于未授权场景。
