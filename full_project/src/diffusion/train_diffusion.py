"""Train a class-conditional DDPM on the TRAIN split of one task.

The model learns p(image | class) and is later used to generate extra images for
under-represented classes (e.g. cardiomegaly, malignant, DR).

Usage:
    python -m src.diffusion.train_diffusion --task heart
    python -m src.diffusion.train_diffusion --task diabetes --steps 30000

Output: checkpoints/diffusion_<task>/ (UNet + scheduler + EMA weights) and sample grids.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler, UNet2DModel
from diffusers.training_utils import EMAModel
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms as T
from torchvision.utils import save_image
from tqdm import tqdm

from src.config import get_device, load_config, resolve, save_json, set_seed
from src.data.datasets import ImageCSVDataset, load_split
from src.diffusion.sampling import sample_images


def build_unet(image_size: int, num_classes: int, channels) -> UNet2DModel:
    # Self-attention only at the lowest resolution (16x16): on a 6 GB GPU, attention at
    # 32x32 as well filled the memory and was ~4x slower for little quality gain.
    n = len(channels)
    return UNet2DModel(
        sample_size=image_size, in_channels=3, out_channels=3, layers_per_block=2,
        block_out_channels=tuple(channels),
        down_block_types=("DownBlock2D",) * (n - 1) + ("AttnDownBlock2D",),
        up_block_types=("AttnUpBlock2D",) + ("UpBlock2D",) * (n - 1),
        num_class_embeds=num_classes,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["cancer", "heart", "diabetes"])
    ap.add_argument("--steps", type=int, help="override diffusion.train_steps")
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    dcfg = dict(cfg["diffusion"])
    torch.backends.cudnn.benchmark = bool(dcfg.get("cudnn_benchmark", False))
    if args.steps:
        dcfg["train_steps"] = args.steps
    if args.batch_size:
        dcfg["batch_size"] = args.batch_size
    tcfg = cfg["tasks"][args.task]
    k, size = len(tcfg["class_names"]), dcfg["image_size"]
    out_dir = resolve(cfg["paths"]["checkpoints"]) / f"diffusion_{args.task}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Only the training split - validation/test images must never leak into synthetic data.
    df = load_split(cfg, args.task, "train")
    tf = [T.Resize((size, size))]
    if tcfg.get("hflip", True):
        tf.append(T.RandomHorizontalFlip())
    tf += [T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)]
    ds = ImageCSVDataset(df, T.Compose(tf))
    # Class-balanced sampling so the model learns the minority class well.
    counts = np.bincount(df["label"], minlength=k)
    w = (1.0 / np.maximum(counts, 1))[df["label"].values]
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(ds))
    loader = DataLoader(ds, batch_size=dcfg["batch_size"], sampler=sampler, drop_last=True,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda")

    model = build_unet(size, k, dcfg["block_out_channels"]).to(device)
    scheduler = DDPMScheduler(num_train_timesteps=dcfg["num_train_timesteps"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=dcfg["lr"], weight_decay=1e-4)
    ema = EMAModel(model.parameters(), decay=0.999, use_ema_warmup=True)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"DDPM {args.task}: {len(ds)} train images, class counts {counts.tolist()}, device={device}")

    total, every = dcfg["train_steps"], dcfg["sample_every"]
    step = 0
    running_sum, running_n = torch.zeros((), device=device), 0
    bar = tqdm(total=total, desc="DDPM steps", mininterval=30)
    while step < total:
        model.train()
        for x, y in loader:
            if step >= total:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            noise = torch.randn_like(x)
            t = torch.randint(0, scheduler.config.num_train_timesteps, (x.size(0),), device=device).long()
            noisy = scheduler.add_noise(x, noise, t)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                pred = model(noisy, t, class_labels=y).sample
            loss = F.mse_loss(pred.float(), noise)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            ema.step(model.parameters())
            # running sum, NOT a list of loss tensors: a kept loss.detach() can pin a
            # batch-sized buffer, which leaked ~4 MB/step and filled the 6 GB GPU
            running_sum = running_sum + loss.detach().float()
            running_n += 1
            step += 1
            bar.update(1)
            if device.type == "cuda" and step % 50 == 0:
                bar.set_postfix(alloc=f"{torch.cuda.memory_allocated() / 2**30:.2f}G",
                                reserved=f"{torch.cuda.memory_reserved() / 2**30:.2f}G", refresh=False)

            if step % every == 0 or step == total:
                print(f"step {step:06d}/{total} loss={(running_sum / max(running_n, 1)).item():.4f}", flush=True)
                running_sum, running_n = torch.zeros((), device=device), 0
                # save EMA weights (they produce cleaner samples)
                ema.store(model.parameters())
                ema.copy_to(model.parameters())
                model.save_pretrained(out_dir)
                scheduler.save_pretrained(out_dir)
                labels = torch.arange(k, device=device).repeat_interleave(4)
                imgs = sample_images(model, scheduler, labels, steps=dcfg["sample_steps"], device=device)
                save_image(imgs, out_dir / f"samples_step{step:06d}.png", nrow=4)
                ema.restore(model.parameters())
                model.train()
    bar.close()

    save_json({"task": args.task, "class_names": tcfg["class_names"], "image_size": size,
               "train_counts": counts.tolist()}, out_dir / "meta.json")
    print(f"saved diffusion model to {out_dir}")


if __name__ == "__main__":
    main()
