"""Shared helpers: config loading, path resolution, seeding, device."""
from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
DISEASE_TASKS = ("cancer", "heart", "diabetes")


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(p: str | Path) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


# CSV columns that hold file paths. They are stored relative to the project root (with
# forward slashes) so the project keeps working after being copied to another folder,
# drive or operating system; in memory they are always absolute.
PATH_COLUMNS = ("path", "orig_path", "mask_path")


def rel_path(p: str | Path) -> str:
    """Path relative to the project root (posix style); paths outside the root stay absolute."""
    p = Path(p)
    if not p.is_absolute():
        return p.as_posix()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def read_table(csv: str | Path) -> pd.DataFrame:
    """Read a data CSV and turn its path columns into absolute paths."""
    df = pd.read_csv(csv)
    for col in PATH_COLUMNS:
        if col in df:
            df[col] = [str(resolve(v)) if isinstance(v, str) else v for v in df[col]]
    return df


def write_table(df: pd.DataFrame, csv: str | Path) -> None:
    """Write a data CSV with its path columns relative to the project root."""
    df = df.copy()
    for col in PATH_COLUMNS:
        if col in df:
            df[col] = [rel_path(v) if isinstance(v, str) else v for v in df[col]]
    Path(csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv, index=False)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """NVIDIA GPU (cuda) if present, else CPU.

    The Apple-silicon GPU (mps) is NOT chosen automatically: on some Macs it returned
    invalid numbers, which made every image look like the first class (histopathology).
    Opt in with DEVICE=mps; DEVICE=cpu|cuda also work.
    """
    forced = os.environ.get("DEVICE")
    if forced:
        return torch.device(forced)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_name(task: str, model_key: str, use_synthetic: bool) -> str:
    return f"{task}_{model_key}{'_syn' if use_synthetic else ''}"


def _to_builtin(o):
    if isinstance(o, dict):
        return {k: _to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_builtin(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) else f
    if isinstance(o, np.ndarray):
        return _to_builtin(o.tolist())
    return o


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_builtin(obj), f, indent=2)
