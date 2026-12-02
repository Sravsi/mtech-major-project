"""Model construction (DeiT + baselines via timm) and checkpoint loading."""
from __future__ import annotations

from pathlib import Path

import timm
import torch


def build_model(timm_name: str, num_classes: int, pretrained: bool = True) -> torch.nn.Module:
    """ImageNet-pretrained backbone with a new classification head."""
    return timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes)


def is_vit(model: torch.nn.Module) -> bool:
    """True for DeiT/ViT models (needed for attention-based explanations)."""
    return hasattr(model, "blocks") and hasattr(model, "patch_embed")


def save_checkpoint(path: str | Path, model, **meta) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), **meta}, path)


def load_checkpoint(path: str | Path, device: torch.device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["timm_name"], ck["num_classes"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck
