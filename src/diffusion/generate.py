"""Generate synthetic images for the minority class(es) of a task.

For every class c:  n_new = min(max_per_class, target_ratio * majority_count - count_c)

Usage:
    python -m src.diffusion.generate --task heart
    python -m src.diffusion.generate --task heart --target_ratio 1.0 --batch_size 64

Output: data/synthetic/<task>/<class>/*.png and data/synthetic/<task>/synthetic.csv
(the CSV is picked up by train_classifier.py --use_synthetic, TRAIN split only).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from diffusers import DDPMScheduler, UNet2DModel
from torchvision.utils import save_image
from tqdm import tqdm

from src.config import get_device, load_config, resolve, set_seed, write_table
from src.data.datasets import load_split
from src.diffusion.sampling import sample_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["cancer", "heart", "diabetes"])
    ap.add_argument("--target_ratio", type=float)
    ap.add_argument("--max_per_class", type=int)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    dcfg = cfg["diffusion"]
    ratio = args.target_ratio if args.target_ratio is not None else dcfg["target_ratio"]
    cap = args.max_per_class or dcfg["max_per_class"]
    steps = args.steps or dcfg["sample_steps"]
    class_names = cfg["tasks"][args.task]["class_names"]

    model_dir = resolve(cfg["paths"]["checkpoints"]) / f"diffusion_{args.task}"
    model = UNet2DModel.from_pretrained(model_dir).to(device)
    scheduler = DDPMScheduler.from_pretrained(model_dir)

    counts = np.bincount(load_split(cfg, args.task, "train")["label"], minlength=len(class_names))
    target = int(ratio * counts.max())
    out_root = resolve(cfg["paths"]["synthetic"]) / args.task
    rows = []
    for c, name in enumerate(class_names):
        n_new = int(min(cap, max(0, target - counts[c])))
        print(f"[{name}] real={counts[c]} -> generating {n_new}")
        if n_new == 0:
            continue
        cdir = out_root / name
        cdir.mkdir(parents=True, exist_ok=True)
        done = 0
        with tqdm(total=n_new) as bar:
            while done < n_new:
                b = min(args.batch_size, n_new - done)
                imgs = sample_images(model, scheduler, torch.full((b,), c, device=device), steps, device)
                for img in imgs:
                    p = cdir / f"syn_{done:05d}.png"
                    save_image(img, p)
                    rows.append({"path": str(p), "label": c, "group": "synthetic", "split": "train"})
                    done += 1
                bar.update(b)

    out_root.mkdir(parents=True, exist_ok=True)
    write_table(pd.DataFrame(rows, columns=["path", "label", "group", "split"]), out_root / "synthetic.csv")
    print(f"wrote {len(rows)} synthetic images -> {out_root / 'synthetic.csv'}")


if __name__ == "__main__":
    main()
