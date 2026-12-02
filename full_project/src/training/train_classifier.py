"""Train a disease head (DeiT or a baseline) or the modality router.

Examples:
    python -m src.training.train_classifier --task diabetes --model deit
    python -m src.training.train_classifier --task diabetes --model deit --use_synthetic
    python -m src.training.train_classifier --task diabetes --model resnet50
    python -m src.training.train_classifier --task modality --model deit_tiny --epochs 3

Outputs:
    checkpoints/<task>_<model>[_syn].pt     best model (by validation ROC-AUC)
    results/<task>_<model>[_syn].json       val history + test metrics + efficiency
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import get_device, load_config, resolve, run_name, save_json, set_seed
from src.data.datasets import ImageCSVDataset, build_transforms, load_split
from src.evaluation.efficiency import measure_efficiency
from src.models.factory import build_model, load_checkpoint, save_checkpoint
from src.training.metrics import compute_metrics, predict


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=["cancer", "heart", "diabetes", "modality"])
    p.add_argument("--model", default="deit", help="key under 'models' in config.yaml")
    p.add_argument("--use_synthetic", action="store_true", help="add diffusion images to train split")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch_size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--num_workers", type=int)
    p.add_argument("--limit", type=int, help="debug: use only N training images")
    p.add_argument("--config", default=None)
    return p.parse_args()


def cosine_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    def fn(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, use_amp):
    model.train()
    total, n = 0.0, 0
    for x, y in tqdm(loader, leave=False, desc="train"):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total += loss.item() * x.size(0)
        n += x.size(0)
    return total / max(n, 1)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()

    tr = dict(cfg["train"])
    for k in ("epochs", "batch_size", "lr", "num_workers"):
        if getattr(args, k) is not None:
            tr[k] = getattr(args, k)
    use_amp = bool(tr["amp"]) and device.type == "cuda"

    tcfg = cfg["tasks"][args.task]
    class_names = tcfg["class_names"]
    k = len(class_names)
    timm_name = cfg["models"][args.model]
    name = run_name(args.task, args.model, args.use_synthetic)
    img_size = cfg["image_size"]
    print(f"== {name} | {timm_name} | device={device} | amp={use_amp}")

    # ---- data
    train_df = load_split(cfg, args.task, "train", args.use_synthetic)
    if args.limit:
        train_df = train_df.sample(min(args.limit, len(train_df)), random_state=cfg["seed"])
    val_df = load_split(cfg, args.task, "val")
    test_df = load_split(cfg, args.task, "test")
    hflip = tcfg.get("hflip", True)
    dl = dict(batch_size=tr["batch_size"], num_workers=tr["num_workers"], pin_memory=device.type == "cuda")
    train_loader = DataLoader(ImageCSVDataset(train_df, build_transforms(img_size, True, hflip)),
                              shuffle=True, drop_last=True, **dl)
    val_loader = DataLoader(ImageCSVDataset(val_df, build_transforms(img_size, False)), **dl)
    test_loader = DataLoader(ImageCSVDataset(test_df, build_transforms(img_size, False)), **dl)
    counts = np.bincount(train_df["label"].astype(int), minlength=k)
    print(f"train={len(train_df)} {dict(zip(class_names, counts.tolist()))} val={len(val_df)} test={len(test_df)}")

    # ---- model / optimisation
    model = build_model(timm_name, k).to(device)
    weight = None
    if tr["class_weighting"]:
        weight = torch.tensor(len(train_df) / (k * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=tr.get("label_smoothing", 0.0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    steps = len(train_loader)
    scheduler = cosine_with_warmup(optimizer, tr["warmup_epochs"] * steps, tr["epochs"] * steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = resolve(cfg["paths"]["checkpoints"]) / f"{name}.pt"
    meta = dict(timm_name=timm_name, model_key=args.model, num_classes=k, class_names=class_names,
                task=args.task, img_size=img_size, use_synthetic=args.use_synthetic)

    # ---- training loop with early stopping on validation ROC-AUC
    best, bad, history = -1.0, 0, []
    for epoch in range(1, tr["epochs"] + 1):
        loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, device, use_amp)
        y, p = predict(model, val_loader, device, use_amp)
        m = compute_metrics(y, p)
        score = m["roc_auc"] if not math.isnan(m["roc_auc"]) else m["f1"]
        history.append({"epoch": epoch, "train_loss": loss, **{f"val_{a}": m[a] for a in
                        ("accuracy", "precision", "recall", "f1", "roc_auc")}})
        print(f"epoch {epoch:02d} loss={loss:.4f} val_acc={m['accuracy']:.4f} "
              f"val_f1={m['f1']:.4f} val_auc={m['roc_auc']:.4f}")
        if score > best:
            best, bad = score, 0
            save_checkpoint(ckpt_path, model, **meta, epoch=epoch, val_score=score)
        else:
            bad += 1
            if bad >= tr["patience"]:
                print(f"early stopping at epoch {epoch}")
                break

    # ---- test with the best checkpoint
    model, _ = load_checkpoint(ckpt_path, device)
    y, p = predict(model, test_loader, device, use_amp)
    test = compute_metrics(y, p)
    eff = measure_efficiency(model, img_size, device)
    print(f"TEST  acc={test['accuracy']:.4f} prec={test['precision']:.4f} rec={test['recall']:.4f} "
          f"f1={test['f1']:.4f} auc={test['roc_auc']:.4f} | params={eff['params_M']:.1f}M "
          f"gflops={eff['gflops']} latency={eff['latency_ms_bs1']:.1f}ms")
    save_json({"run": name, **meta, "train_size": len(train_df), "history": history,
               "test": test, "efficiency": eff}, resolve(cfg["paths"]["results"]) / f"{name}.json")
    print(f"saved {ckpt_path}")


if __name__ == "__main__":
    main()
