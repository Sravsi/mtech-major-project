"""Download the public datasets with the Kaggle CLI into data/raw/.

Setup (once):
  1. pip install kaggle
  2. kaggle.com -> Settings -> API -> "Create New Token" -> save kaggle.json to
     Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json     Linux/Mac: ~/.kaggle/kaggle.json
  3. For APTOS open https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules
     and accept the competition rules (otherwise you get "403 Forbidden").

Usage:
    python scripts/download_datasets.py                       # breakhis + aptos (small ones)
    python scripts/download_datasets.py --datasets nih        # ~45 GB!
    python scripts/download_datasets.py --datasets nih_meta   # only the NIH CSV files

IDRiD (for explanation-quality masks) must be downloaded manually - see DATASETS.md.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

DATASETS = {
    "breakhis": ["datasets", "download", "-d", "ambarish/breakhis", "--unzip"],
    "aptos":    ["competitions", "download", "-c", "aptos2019-blindness-detection"],
    "nih":      ["datasets", "download", "-d", "nih-chest-xrays/data", "--unzip"],
}
TARGET = {"breakhis": "breakhis", "aptos": "aptos2019", "nih": "nih_chestxray14", "nih_meta": "nih_chestxray14"}


def run(cmd, cwd=None):
    print(">", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=cwd)


def download_deepdrid():
    """DeepDRiD from GitHub (CC BY-SA 4.0, no Kaggle account needed). Only the regular
    fundus images (~1 GB) are fetched, not the ultra-widefield ones."""
    out = RAW / "deepdrid"
    if not shutil.which("git"):
        sys.exit("git not found - install Git, or download "
                 "https://github.com/deepdrdoc/DeepDRiD/archive/refs/heads/master.zip into data/raw/deepdrid")
    if not (out / ".git").exists():
        run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
             "https://github.com/deepdrdoc/DeepDRiD.git", str(out)])
    run(["git", "sparse-checkout", "set", "regular_fundus_images"], cwd=out)
    print(f"[deepdrid] done -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["breakhis", "deepdrid"],
                    choices=["breakhis", "deepdrid", "aptos", "nih", "nih_meta"])
    args = ap.parse_args()
    if args.datasets == ["deepdrid"]:
        download_deepdrid()
        return
    kaggle = shutil.which("kaggle")
    if not kaggle:   # not on PATH: look next to the running Python (venv Scripts/ or bin/)
        for cand in (Path(sys.executable).parent / "kaggle.exe", Path(sys.executable).parent / "kaggle"):
            if cand.exists():
                kaggle = str(cand)
                break
    if not kaggle:
        sys.exit("kaggle CLI not found - run: pip install kaggle")

    for name in args.datasets:
        if name == "deepdrid":
            download_deepdrid()
            continue
        out = RAW / TARGET[name]
        out.mkdir(parents=True, exist_ok=True)
        before = set(out.glob("*.zip"))
        if name == "nih_meta":
            for f in ("Data_Entry_2017.csv", "BBox_List_2017.csv"):
                run([kaggle, "datasets", "download", "-d", "nih-chest-xrays/data", "-f", f, "-p", str(out)])
        else:
            run([kaggle, *DATASETS[name], "-p", str(out)])
        # competitions / single files are not auto-unzipped. Only touch zips this step created,
        # and never one that another download is still writing (it has a .kaggle-partial marker).
        for z in set(out.glob("*.zip")) - before:
            if Path(str(z) + ".kaggle-partial").exists():
                continue
            print(f"extracting {z.name}")
            with zipfile.ZipFile(z) as zf:
                zf.extractall(out)
            z.unlink()
        print(f"[{name}] done -> {out}")


if __name__ == "__main__":
    main()
