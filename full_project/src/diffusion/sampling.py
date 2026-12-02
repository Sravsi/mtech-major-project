"""Fast DDIM sampling from a trained class-conditional UNet."""
from __future__ import annotations

import torch
from diffusers import DDIMScheduler


@torch.no_grad()
def sample_images(model, train_scheduler, labels: torch.Tensor, steps: int, device) -> torch.Tensor:
    """Returns images in [0,1], shape (N,3,H,W)."""
    model.eval()
    sched = DDIMScheduler.from_config(train_scheduler.config)
    sched.set_timesteps(steps)
    size = model.config.sample_size
    x = torch.randn(len(labels), 3, size, size, device=device)
    for t in sched.timesteps:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            eps = model(x, t, class_labels=labels).sample
        x = sched.step(eps.float(), t, x).prev_sample
    return ((x.clamp(-1, 1) + 1) / 2).float()
