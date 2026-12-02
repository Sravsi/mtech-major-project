"""Run the full experiment grid used in the thesis (baselines vs DeiT vs DeiT + diffusion).

    python scripts/run_experiments.py                    # everything
    python scripts/run_experiments.py --tasks diabetes   # one disease
    python scripts/run_experiments.py --skip_diffusion   # no synthetic-data runs

Each step is skipped if its output already exists, so the script can be re-run after a crash.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ["resnet50", "efficientnet_b0", "vit"]


def step(args, done_marker: Path | None = None):
    if done_marker is not None and done_marker.exists():
        print(f"skip (exists): {done_marker.relative_to(ROOT)}")
        return
    cmd = [sys.executable, "-m", *args]
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["cancer", "heart", "diabetes"])
    ap.add_argument("--skip_diffusion", action="store_true")
    ap.add_argument("--skip_baselines", action="store_true")
    a = ap.parse_args()
    ck, res = ROOT / "checkpoints", ROOT / "results"

    step(["src.data.prepare"])
    step(["src.data.cache"])          # fast resized copies (re-uses existing ones)
    step(["src.training.train_classifier", "--task", "modality", "--model", "deit_tiny", "--epochs", "3"],
         ck / "modality_deit_tiny.pt")
    for t in a.tasks:
        if not a.skip_baselines:
            for m in BASELINES:
                step(["src.training.train_classifier", "--task", t, "--model", m], res / f"{t}_{m}.json")
        step(["src.training.train_classifier", "--task", t, "--model", "deit"], res / f"{t}_deit.json")
        if not a.skip_diffusion:
            step(["src.diffusion.train_diffusion", "--task", t], ck / f"diffusion_{t}" / "meta.json")
            step(["src.diffusion.generate", "--task", t], ROOT / "data" / "synthetic" / t / "synthetic.csv")
            step(["src.diffusion.fid", "--task", t], res / f"fid_{t}.json")
            step(["src.training.train_classifier", "--task", t, "--model", "deit", "--use_synthetic"],
                 res / f"{t}_deit_syn.json")
    step(["src.xai.prepare_masks"], ROOT / "data" / "processed" / "xai_masks.csv")
    for t in a.tasks:
        step(["src.xai.evaluate_xai", "--task", t, "--checkpoint", f"checkpoints/{t}_deit.pt"],
             res / f"xai_{t}_deit.json")
    step(["src.evaluation.compare"])


if __name__ == "__main__":
    main()
