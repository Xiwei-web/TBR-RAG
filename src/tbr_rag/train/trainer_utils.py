from __future__ import annotations

from pathlib import Path
from typing import Any

from tbr_rag.model.llava_med import LlavaMedInterface, LlavaMedRuntimeConfig
from tbr_rag.utils.config import load_yaml


def build_llava_med_from_configs(model_cfg_path: str) -> LlavaMedInterface:
    cfg = load_yaml(model_cfg_path)
    runtime = LlavaMedRuntimeConfig(**cfg["model"])
    model = LlavaMedInterface(runtime).load_base_model()
    return model


def maybe_attach_lora(model: LlavaMedInterface, train_cfg: dict[str, Any]) -> LlavaMedInterface:
    lora_cfg = train_cfg.get("training", {}).get("lora")
    if lora_cfg:
        model.attach_lora(lora_cfg)
        if hasattr(model.model, "print_trainable_parameters"):
            model.model.print_trainable_parameters()
    return model


def ensure_output_dir(path: str) -> Path:
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir
