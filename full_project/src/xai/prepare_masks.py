"""Build ground-truth lesion masks for measuring explanation quality (pointing game).

* diabetes : IDRiD segmentation masks (microaneurysms, haemorrhages, exudates...) -> union mask
* heart    : NIH ChestX-ray14 BBox_List_2017.csv boxes labelled "Cardiomegaly" -> box mask

Output: data/processed/xai_masks/<task>/*.png and data/processed/xai_masks.csv
        (columns: task, path, mask_path)

Usage:
    python -m src.xai.prepare_masks
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src.config import load_config, resolve, write_table

def idrid_masks(cfg, out_dir) -> list[dict]:
    root = resolve(cfg.get("xai", {}).get("idrid_dir", "data/raw/idrid"))
    if not root.exists():
        print(f"[idrid] {root} not found - skipping (see DATASETS.md)")
        return []
    masks: dict[str, np.ndarray] = {}
    for m in root.rglob("*.tif"):
        img_id = "_".join(m.stem.split("_")[:2])            # IDRiD_01_MA -> IDRiD_01
        arr = np.asarray(Image.open(m).convert("L")) > 0
        masks[img_id] = arr if img_id not in masks else (masks[img_id] | arr)
    images = {p.stem: p for p in root.rglob("*.jpg") if "segmentation" in str(p).lower()}
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for img_id, arr in masks.items():
        if img_id not in images:
            continue
        mp = out_dir / f"{img_id}.png"
        Image.fromarray(arr.astype(np.uint8) * 255).save(mp)
        rows.append({"task": "diabetes", "path": str(images[img_id]), "mask_path": str(mp)})
    print(f"[idrid] {len(rows)} lesion masks")
    return rows


def nih_bbox_masks(cfg, out_dir) -> list[dict]:
    root = resolve(cfg["tasks"]["heart"]["raw_dir"])
    found = sorted(root.rglob("BBox_List_2017.csv")) if root.exists() else []
    if not found:
        print(f"[nih] BBox_List_2017.csv not found under {root} - skipping")
        return []
    bb = pd.read_csv(found[0])
    bb = bb[bb.iloc[:, 1] == "Cardiomegaly"]
    images = {p.name: p for p in root.rglob("*.png")}
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, r in bb.iterrows():
        name = r.iloc[0]
        if name not in images:
            continue
        x, y, w, h = (float(v) for v in r.iloc[2:6])
        size = Image.open(images[name]).size
        mask = Image.new("L", size, 0)
        ImageDraw.Draw(mask).rectangle([x, y, x + w, y + h], fill=255)
        mp = out_dir / name
        mask.save(mp)
        rows.append({"task": "heart", "path": str(images[name]), "mask_path": str(mp)})
    print(f"[nih] {len(rows)} cardiomegaly boxes")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)
    base = resolve(cfg["paths"]["processed"]) / "xai_masks"
    rows = idrid_masks(cfg, base / "diabetes") + nih_bbox_masks(cfg, base / "heart")
    write_table(pd.DataFrame(rows, columns=["task", "path", "mask_path"]), base.parent / "xai_masks.csv")
    print(f"wrote {len(rows)} rows -> {base.parent / 'xai_masks.csv'}")


if __name__ == "__main__":
    main()
