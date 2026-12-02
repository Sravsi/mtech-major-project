"""Explanation-quality evaluation.

1. Deletion / Insertion AUC (Petsiuk et al., 2018) on test images - no labels needed.
   Deletion: remove the most important patches first; a good map makes confidence drop fast (LOWER is better).
   Insertion: add the most important patches to a blurred image; confidence should rise fast (HIGHER is better).
2. Pointing game (Zhang et al., 2018) against expert masks (IDRiD lesions / NIH cardiomegaly boxes):
   hit if the heat-map maximum falls inside the lesion (HIGHER is better).
A random heat-map is always reported as a sanity baseline.

Usage:
    python -m src.xai.evaluate_xai --task diabetes --checkpoint checkpoints/diabetes_deit.pt
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm

from src.config import get_device, load_config, read_table, resolve, save_json, set_seed
from src.data.datasets import build_transforms, load_split
from src.models.factory import is_vit, load_checkpoint
from src.xai.explainers import build_explainers, upsample


@torch.no_grad()
def _curve_auc(model, x, heat, target, mode, patch, n_steps):
    """x: (1,3,H,W); heat: (gh,gw) numpy. Returns AUC of class probability vs fraction of patches."""
    gh, gw = heat.shape
    order = np.argsort(-heat.flatten())
    n = gh * gw
    ks = np.linspace(0, n, n_steps + 1).astype(int)
    baseline = torch.zeros_like(x) if mode == "deletion" else TF.gaussian_blur(x, 31, 10.0)
    batch = []
    for k in ks:
        m = torch.zeros(n, device=x.device)
        m[torch.as_tensor(order[:k].copy(), device=x.device)] = 1
        m = m.view(1, 1, gh, gw).repeat_interleave(patch, 2).repeat_interleave(patch, 3)
        batch.append(x * (1 - m) + baseline * m if mode == "deletion" else baseline * (1 - m) + x * m)
    probs = torch.softmax(model(torch.cat(batch)).float(), 1)[:, target].cpu().numpy()
    trapezoid = getattr(np, "trapezoid", None) or np.trapz   # numpy 2 renamed trapz
    return float(trapezoid(probs, ks / n))


def pointing_game(model, explainers, masks_df, img_size, device, tol=7):
    tf = build_transforms(img_size, False)
    hits = {k: [] for k in [*explainers, "random"]}
    for _, r in tqdm(masks_df.iterrows(), total=len(masks_df), desc="pointing game"):
        x = tf(Image.open(r["path"]).convert("RGB")).unsqueeze(0).to(device)
        m = Image.open(r["mask_path"]).convert("L").resize((img_size, img_size), Image.NEAREST)
        m = torch.from_numpy(np.asarray(m) > 0).float()[None, None]
        m = F.max_pool2d(m, 2 * tol + 1, stride=1, padding=tol)[0, 0].numpy() > 0   # tolerance
        for name, fn in explainers.items():
            h = upsample(fn(x), (img_size, img_size))
            yy, xx = np.unravel_index(h.argmax(), h.shape)
            hits[name].append(bool(m[yy, xx]))
        hits["random"].append(float(m.mean()))       # expected hit rate of a random point
    return {k: float(np.mean(v)) for k, v in hits.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["cancer", "heart", "diabetes"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n_images", type=int, default=200)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    model, ck = load_checkpoint(resolve(args.checkpoint), device)
    if not is_vit(model):
        raise SystemExit("XAI evaluation here is for DeiT/ViT checkpoints.")
    img_size = ck["img_size"]
    patch = img_size // model.patch_embed.grid_size[0]
    explainers = build_explainers(model)
    rng = np.random.default_rng(cfg["seed"])

    test = load_split(cfg, args.task, "test")
    test = test.sample(min(args.n_images, len(test)), random_state=cfg["seed"])
    tf = build_transforms(img_size, False)
    scores = {f"{m}_{k}": [] for m in [*explainers, "random"] for k in ("deletion", "insertion")}
    for path in tqdm(test["path"], desc="deletion/insertion"):
        x = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            target = int(model(x).argmax(1))
        maps = {n: fn(x, target) for n, fn in explainers.items()}
        maps["random"] = rng.random(maps["gradcam"].shape)
        for n, h in maps.items():
            for mode in ("deletion", "insertion"):
                scores[f"{n}_{mode}"].append(_curve_auc(model, x, h, target, mode, patch, args.steps))
    result = {"task": args.task, "checkpoint": args.checkpoint, "n_images": len(test),
              "deletion_insertion": {k: float(np.mean(v)) for k, v in scores.items()}}

    masks_csv = resolve(cfg["paths"]["processed"]) / "xai_masks.csv"
    if masks_csv.exists():
        mdf = read_table(masks_csv)
        mdf = mdf[mdf.task == args.task]
        # prefer images not seen in training (NIH boxes may overlap the train split)
        tr = load_split(cfg, args.task, "train")
        train_paths = set(tr["orig_path"] if "orig_path" in tr else tr["path"])
        unseen = mdf[~mdf.path.isin(train_paths)]
        if len(unseen) < len(mdf):
            print(f"[pointing] using {len(unseen)}/{len(mdf)} masked images not in the train split")
        if len(unseen):
            result["pointing_game"] = pointing_game(model, explainers, unseen, img_size, device)
            result["pointing_game_n"] = len(unseen)

    for k, v in result.items():
        print(k, ":", v)
    save_json(result, resolve(cfg["paths"]["results"]) / f"xai_{args.task}_{ck['model_key']}.json")


if __name__ == "__main__":
    main()
