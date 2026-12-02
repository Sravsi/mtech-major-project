"""Gradio demo: upload one medical image -> Vision Agent report with heat-maps.

    python app.py        # then open http://127.0.0.1:7860
"""
from __future__ import annotations

import os
import tempfile

# On Apple-silicon Macs, run any operation the GPU (mps) lacks on the CPU instead of failing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from pathlib import Path

import gradio as gr

from src.agent.vision_agent import VisionAgent
from src.config import load_config

agent = VisionAgent(load_config())


def analyse(image_path: str, run_all: bool):
    out = Path(tempfile.mkdtemp(prefix="report_"))
    r = agent.run(image_path, out, run_all_heads=run_all)
    gallery = [(str(out / fn), f"{f['task']} - {m.replace('_', ' ')}")
               for f in r["findings"] for m, fn in f["explanations"].items()]
    trace = "\n".join(f"{i + 1}. **{s['step']}** - {s['detail']}" for i, s in enumerate(r["decision_trace"]))
    rows = [[f["disease"], f["prediction"], f"{f['confidence']:.1%}",
             {True: "yes", False: "NO", None: "-"}[f["in_domain"]]] for f in r["findings"]]
    return r["summary"], rows, gallery, trace, str(out / "report.html")


with gr.Blocks(title="Agentic Explainable Multi-Disease Detection") as demo:
    gr.Markdown("## Agentic Explainable Multi-Disease Detection (DeiT + Diffusion + XAI)\n"
                "Upload a breast histopathology image, a chest X-ray or a retinal fundus photo. "
                "*Research prototype - not for clinical use.*")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="filepath", label="Medical image")
            run_all = gr.Checkbox(label="Run all disease heads", value=False)
            btn = gr.Button("Analyse", variant="primary")
        with gr.Column(scale=2):
            summary = gr.Textbox(label="Agent summary", lines=4)
            table = gr.Dataframe(headers=["Disease", "Prediction", "Confidence", "Matches image type"])
            gallery = gr.Gallery(label="Explanations (Attention Rollout / Grad-CAM)", columns=4)
            trace = gr.Markdown()
            report = gr.File(label="Full HTML report")
    btn.click(analyse, [inp, run_all], [summary, table, gallery, trace, report])

if __name__ == "__main__":
    demo.launch()
