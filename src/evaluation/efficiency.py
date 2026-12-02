"""Computational-efficiency measures: parameters, GFLOPs, inference latency."""
from __future__ import annotations

import statistics
import time

import torch


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def count_gflops(model, img_size: int, device) -> float:
    from torch.utils.flop_counter import FlopCounterMode
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    with FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 1e9


@torch.no_grad()
def latency_ms(model, img_size: int, device, runs: int = 50, warmup: int = 10) -> float:
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(runs):
        sync()
        t0 = time.perf_counter()
        model(x)
        sync()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def measure_efficiency(model, img_size: int, device) -> dict:
    out = {"params_M": count_params(model) / 1e6, "device": str(device)}
    try:
        out["gflops"] = count_gflops(model, img_size, device)
    except Exception as e:  # FLOP counting is best-effort
        out["gflops"] = None
        print(f"[efficiency] FLOP count failed: {e}")
    out["latency_ms_bs1"] = latency_ms(model, img_size, device)
    return out
