"""Explainable-AI methods for DeiT / ViT.

* AttentionRollout  (Abnar & Zuidema, 2020) - how attention flows from the [CLS] token to patches.
* ViTGradCAM        (Selvaraju et al., 2017, adapted to transformer tokens) - class-specific.

Both return a heat-map on the patch grid (14x14 for 224px / patch 16), values in [0,1].
"""
from __future__ import annotations

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image


def _normalize(m: torch.Tensor) -> np.ndarray:
    m = m - m.min()
    return (m / (m.max() + 1e-8)).detach().cpu().numpy()


def _grid(model, n_tokens: int):
    gs = getattr(model.patch_embed, "grid_size", None)
    if gs is not None:
        return tuple(gs)
    side = int(round(n_tokens ** 0.5))
    return side, side


class AttentionRollout:
    def __init__(self, model, head_fusion: str = "mean", discard_ratio: float = 0.0):
        self.model, self.head_fusion, self.discard_ratio = model, head_fusion, discard_ratio
        self.attns, self.active = [], False
        for blk in model.blocks:
            blk.attn.fused_attn = False          # fused SDPA hides the attention matrix
            blk.attn.attn_drop.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        if self.active:
            self.attns.append(out.detach())

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, target: int | None = None) -> np.ndarray:
        self.attns, self.active = [], True
        try:
            self.model(x)
        finally:
            self.active = False
        if not self.attns:
            raise RuntimeError("No attention captured - timm version may use a different Attention module.")
        n = self.attns[0].size(-1)
        result = torch.eye(n, device=x.device)
        for a in self.attns:
            a = a[0].max(0).values if self.head_fusion == "max" else a[0].mean(0)
            if self.discard_ratio > 0:
                flat = a.flatten()
                k = int(flat.numel() * self.discard_ratio)
                idx = flat.topk(k, largest=False).indices
                flat[idx[idx != 0]] = 0
                a = flat.view(n, n)
            a = a + torch.eye(n, device=x.device)
            a = a / a.sum(-1, keepdim=True)
            result = a @ result
        p = getattr(self.model, "num_prefix_tokens", 1)
        mask = result[0, p:]
        return _normalize(mask.reshape(*_grid(self.model, mask.numel())))


class ViTGradCAM:
    def __init__(self, model, layer=None):
        self.model = model
        self.act = self.grad = None
        (layer or model.blocks[-1].norm1).register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        if out.requires_grad:
            self.act = out
            out.register_hook(lambda g: setattr(self, "grad", g))

    def __call__(self, x: torch.Tensor, target: int | None = None) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            if target is None:
                target = int(logits.argmax(1))
            logits[0, target].backward()
        p = getattr(self.model, "num_prefix_tokens", 1)
        act, grad = self.act[0, p:], self.grad[0, p:]          # (N, C)
        cam = torch.relu((act * grad.mean(0)).sum(-1))
        return _normalize(cam.reshape(*_grid(self.model, cam.numel())))


def build_explainers(model) -> dict:
    return {"attention_rollout": AttentionRollout(model), "gradcam": ViTGradCAM(model)}


def upsample(heat: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Patch-grid heat-map -> (H,W) float map in [0,1]."""
    im = Image.fromarray((heat * 255).astype(np.uint8)).resize(size, Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def overlay(img: Image.Image, heat: np.ndarray, alpha: float = 0.45) -> Image.Image:
    img = img.convert("RGB")
    h = upsample(heat, img.size)
    colored = (colormaps["jet"](h)[..., :3] * 255).astype(np.uint8)
    return Image.blend(img, Image.fromarray(colored), alpha)
