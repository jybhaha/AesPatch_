"""
YAML 配置扁平化与目标美学模型加载（训练 / 推理共用）。
"""
import os

import torch
import yaml


def load_config(yaml_path: str) -> object:
    with open(yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    flat = {}

    def _flatten(d, parent_key=""):
        for k, v in d.items():
            if isinstance(v, dict):
                _flatten(v, k)
            else:
                flat[k] = v

    _flatten(raw)
    flat["target_model_paths"] = dict(raw.get("target_models") or {})
    _atk = raw.get("attack") or {}
    if _atk:
        flat["attack_mode"] = _atk.get("attack_mode", _atk.get("mode", "both"))
    _tr = raw.get("training") or {}
    for _key in ("attack_loss_head_weights", "val_best_asr_weights"):
        _v = _tr.get(_key)
        if isinstance(_v, dict):
            flat[_key] = {str(_k): float(_val) for _k, _val in _v.items()}
    if _tr.get("val_best_metric") is not None:
        flat["val_best_metric"] = str(_tr.get("val_best_metric")).strip()
    return type("Config", (), flat)()


def load_target_model(name: str, path: str) -> torch.nn.Module:
    """
    根据名称加载 IAA 目标模型（与训练侧一致）。
    """
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"  [ModelLoader] 加载 {name} ← {path}")

    if name.startswith("NIMA"):
        from models.target_models.nima import load_nima

        return load_nima(name, path)
    if name == "MUSIQ":
        from models.target_models.musiq import load_musiq

        return load_musiq(path)
    if name == "LAION_Aesthetics":
        from models.target_models.laion_aesthetics import load_laion_aesthetics

        return load_laion_aesthetics(path)
    if name in ("MUSIQ_AVA", "TOPIQ_IAA_RES50", "TOPIQ_IAA_SWIN"):
        from models.target_models.pyiqa_iaa_metrics import load_pyiqa_iaa

        return load_pyiqa_iaa(name, path)
    raise ValueError(f"未知模型: {name}，请在 models/target_models/ 中添加加载代码")
