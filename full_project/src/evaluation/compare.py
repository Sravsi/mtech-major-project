"""Collect every results/*.json from train_classifier.py into one comparison table.

Usage:
    python -m src.evaluation.compare
Writes results/comparison.csv and results/comparison.md
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from src.config import load_config, resolve

COLS = ["task", "model", "synthetic", "accuracy", "precision", "recall", "f1", "roc_auc",
        "sensitivity", "specificity", "params_M", "gflops", "latency_ms_bs1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)
    res_dir = resolve(cfg["paths"]["results"])
    rows = []
    for p in sorted(res_dir.glob("*.json")):
        r = json.loads(p.read_text())
        if "test" not in r:          # skip fid_*/xai_* files
            continue
        t, eff = r["test"], r["efficiency"]
        rows.append({"task": r["task"], "model": r["model_key"], "synthetic": r["use_synthetic"],
                     **{k: t.get(k) for k in COLS[3:10]},
                     **{k: eff.get(k) for k in ("params_M", "gflops", "latency_ms_bs1")}})
    if not rows:
        raise SystemExit("No results yet - train some models first.")
    df = pd.DataFrame(rows, columns=COLS).sort_values(["task", "model", "synthetic"])
    df.to_csv(res_dir / "comparison.csv", index=False)

    lines = []
    for task, g in df.groupby("task"):
        lines.append(f"\n### {task}\n")
        lines.append("| " + " | ".join(COLS[1:]) + " |")
        lines.append("|" + "---|" * (len(COLS) - 1))
        for _, r in g.iterrows():
            cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in r[COLS[1:]]]
            lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    (res_dir / "comparison.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
