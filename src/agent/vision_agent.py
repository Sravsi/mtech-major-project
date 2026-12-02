"""The Vision Agent: receives one medical image and coordinates the whole detection process.

Agent loop (every decision is written to the report's "decision trace"):
  1. PERCEIVE  - load the image and run quality checks (size, blank image).
  2. ROUTE     - DeiT-tiny router predicts the image modality (histopathology / chest X-ray / fundus).
  3. PLAN      - confident -> run the matching disease head;
                 low confidence or run_all_heads -> run every head and flag out-of-domain results.
  4. ACT       - each DeiT disease head predicts; the XAI module explains (Attention Rollout + Grad-CAM).
  5. REPORT    - combine predictions + explanations + trace into one JSON + HTML report.

Usage:
    python -m src.agent.vision_agent --image path/to/image.png
    python -m src.agent.vision_agent --image img.png --run_all_heads
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.config import DISEASE_TASKS, get_device, load_config, resolve, save_json
from src.data.datasets import build_transforms
from src.models.factory import is_vit, load_checkpoint
from src.xai.explainers import build_explainers, overlay


class VisionAgent:
    def __init__(self, cfg: dict, device: torch.device | None = None):
        self.cfg, self.acfg = cfg, cfg["agent"]
        self.device = device or get_device()
        self.img_size = cfg["image_size"]
        self.tf = build_transforms(self.img_size, train=False)

        self.router = self.router_meta = None
        rp = resolve(self.acfg["router_checkpoint"])
        if rp.exists():
            self.router, self.router_meta = load_checkpoint(rp, self.device)
        else:
            print(f"[agent] router not found ({rp}) - all heads will run")

        self.heads, self.explainers = {}, {}
        for task, path in self.acfg["heads"].items():
            p = resolve(path)
            if not p.exists():
                print(f"[agent] head '{task}' not found ({p}) - skipped")
                continue
            model, meta = load_checkpoint(p, self.device)
            self.heads[task] = (model, meta)
            if is_vit(model):
                self.explainers[task] = build_explainers(model)
        if not self.heads:
            raise RuntimeError("No disease heads available - train them first (see README).")
        self.modality_to_task = {cfg["tasks"][t]["modality"]: t for t in DISEASE_TASKS}

    # ------------------------------------------------------------------ tools
    def check_quality(self, img: Image.Image) -> list[str]:
        issues = []
        if min(img.size) < self.acfg["min_image_side"]:
            issues.append(f"image is very small ({img.size[0]}x{img.size[1]})")
        if np.asarray(img.convert("L"), dtype=np.float32).std() < self.acfg["min_pixel_std"]:
            issues.append("image is almost uniform (blank or corrupted?)")
        return issues

    def _fall_back_to_cpu(self) -> None:
        """Move every model to the CPU (used when a GPU returns NaN/inf)."""
        print(f"[agent] WARNING: {self.device} returned invalid numbers - switching to the CPU")
        self.device = torch.device("cpu")
        if self.router is not None:
            self.router.to(self.device)
        for model, _ in self.heads.values():
            model.to(self.device)

    def _probs(self, model, x):
        probs = torch.softmax(model(x).float(), 1)[0].cpu().numpy()
        if not np.isfinite(probs).all() and self.device.type != "cpu":
            self._fall_back_to_cpu()
            probs = torch.softmax(model(x.cpu()).float(), 1)[0].cpu().numpy()
        if not np.isfinite(probs).all():
            raise RuntimeError("the model returned invalid numbers (NaN) - is the checkpoint file damaged?")
        return probs

    @torch.no_grad()
    def route(self, x):
        probs = self._probs(self.router, x)
        names = self.router_meta["class_names"]
        i = int(probs.argmax())
        return names[i], float(probs[i]), dict(zip(names, map(float, probs)))

    @torch.no_grad()
    def predict(self, task, x):
        model, meta = self.heads[task]
        return meta["class_names"], self._probs(model, x.to(self.device))

    # ------------------------------------------------------------------ loop
    def run(self, image_path: str | Path, out_dir: str | Path | None = None, run_all_heads=None) -> dict:
        t0 = time.perf_counter()
        trace = []
        log = lambda step, msg: trace.append({"step": step, "detail": msg})  # noqa: E731
        image_path = Path(image_path)
        out_dir = Path(out_dir or resolve(self.cfg["paths"]["reports"]) /
                       f"{image_path.stem}_{datetime.now():%Y%m%d_%H%M%S}")
        out_dir.mkdir(parents=True, exist_ok=True)
        run_all = self.acfg["run_all_heads"] if run_all_heads is None else run_all_heads

        # 1. perceive
        img = Image.open(image_path).convert("RGB")
        issues = self.check_quality(img)
        log("perceive", f"loaded {image_path.name} ({img.size[0]}x{img.size[1]}); "
                        + ("quality issues: " + "; ".join(issues) if issues else "quality checks passed"))
        x = self.tf(img).unsqueeze(0).to(self.device)

        # 2. route  3. plan
        modality = conf = None
        modality_probs = {}
        if self.router is not None:
            modality, conf, modality_probs = self.route(x)
            log("route", f"modality = {modality} (confidence {conf:.2f})")
        routed_task = self.modality_to_task.get(modality)
        thr = self.acfg["modality_confidence_threshold"]
        if run_all:
            tasks = list(self.heads)
            log("plan", "run_all_heads enabled -> running every disease head")
        elif routed_task in self.heads and conf is not None and conf >= thr:
            tasks = [routed_task]
            log("plan", f"confidence >= {thr} -> running only the '{routed_task}' head")
        else:
            tasks = list(self.heads)
            why = "no router" if self.router is None else (
                f"confidence {conf:.2f} < {thr}" if routed_task in self.heads else f"no head for '{modality}'")
            log("plan", f"{why} -> running all heads; results flagged for review")

        # 4. act
        x = x.to(self.device)   # the router may have switched to the CPU
        findings = []
        img_resized = img.resize((self.img_size, self.img_size))
        for task in tasks:
            names, probs = self.predict(task, x)
            i = int(probs.argmax())
            in_domain = (task == routed_task) if routed_task else None
            f = {
                "task": task,
                "disease": self.cfg["tasks"][task]["display_name"],
                "prediction": names[i],
                "positive": i != 0,
                "confidence": float(probs[i]),
                "probabilities": dict(zip(names, map(float, probs))),
                "in_domain": in_domain,
                "explanations": {},
            }
            for method, fn in self.explainers.get(task, {}).items():
                heat = fn(x, i)
                p = out_dir / f"{task}_{method}.png"
                overlay(img_resized, heat).save(p)
                f["explanations"][method] = p.name
            log("act", f"{task}: {names[i]} (p={probs[i]:.2f})"
                       + ("" if in_domain in (True, None) else " [image modality does not match this head]"))
            findings.append(f)

        img_resized.save(out_dir / "input.png")
        report = {
            "image": str(image_path),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "quality_issues": issues,
            "modality": modality, "modality_confidence": conf, "modality_probabilities": modality_probs,
            "findings": findings,
            "summary": summarize(findings, modality, conf, thr, issues),
            "decision_trace": trace,
            "runtime_s": round(time.perf_counter() - t0, 3),
        }
        log("report", f"report written to {out_dir}")
        save_json(report, out_dir / "report.json")
        from src.agent.report import write_html
        write_html(report, out_dir / "report.html")
        return report


def summarize(findings, modality, conf, thr, issues) -> str:
    lines = []
    if modality:
        lines.append(f"The image was identified as {modality.replace('_', ' ')} (confidence {conf:.0%}).")
    for f in findings:
        if f["in_domain"] is False:
            continue
        status = "POSITIVE" if f["positive"] else "negative"
        lines.append(f"{f['disease']}: {status} - predicted '{f['prediction']}' "
                     f"with probability {f['confidence']:.0%}.")
    flagged = [f["task"] for f in findings if f["in_domain"] is False]
    if flagged:
        lines.append(f"Heads {', '.join(flagged)} were also run but do not match the image type; "
                     "their outputs are not reliable.")
    if conf is not None and conf < thr:
        lines.append("Image type uncertain - a clinician should verify which result applies.")
    if issues:
        lines.append("Image quality concerns: " + "; ".join(issues) + ".")
    lines.append("Highlighted regions in the heat-maps show what influenced each prediction.")
    return " ".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--run_all_heads", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    agent = VisionAgent(load_config(args.config))
    report = agent.run(args.image, args.out, run_all_heads=args.run_all_heads or None)
    print("\n" + report["summary"])
    for step in report["decision_trace"]:
        print(f"  [{step['step']}] {step['detail']}")


if __name__ == "__main__":
    main()
