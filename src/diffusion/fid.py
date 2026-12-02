"""Quality of synthetic images: FID between real (train) and synthetic images, per class.
Lower FID = synthetic images are statistically closer to real ones.

Usage:
    python -m src.diffusion.fid --task heart
"""
from __future__ import annotations

import argparse

import pandas as pd
import torch
from PIL import Image
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision import transforms as T

from src.config import get_device, load_config, read_table, resolve, save_json
from src.data.datasets import load_split


def _feed(fid, paths, real, size, device, bs=64):
    tf = T.Compose([T.Resize((size, size)), T.ToTensor()])
    for i in range(0, len(paths), bs):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + bs]]).to(device)
        fid.update(x, real=real)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["cancer", "heart", "diabetes"])
    ap.add_argument("--max_images", type=int, default=2000)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    size = cfg["diffusion"]["image_size"]
    names = cfg["tasks"][args.task]["class_names"]
    real = load_split(cfg, args.task, "train")
    syn = read_table(resolve(cfg["paths"]["synthetic"]) / args.task / "synthetic.csv")

    results = {}
    for c, name in enumerate(names):
        r = real[real.label == c]["path"].tolist()[: args.max_images]
        s = syn[syn.label == c]["path"].tolist()[: args.max_images]
        if len(r) < 10 or len(s) < 10:
            continue
        fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
        _feed(fid, r, True, size, device)
        _feed(fid, s, False, size, device)
        results[name] = float(fid.compute())
        print(f"[{args.task}/{name}] FID = {results[name]:.2f}  (real={len(r)}, synthetic={len(s)})")
    save_json(results, resolve(cfg["paths"]["results"]) / f"fid_{args.task}.json")


if __name__ == "__main__":
    main()
