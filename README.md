# An Agentic Explainable Multi-Disease Detection Framework Using Vision Transformers (DeiT) and Diffusion Models

M.Tech major project codebase. A **Vision Agent** receives one medical image, works out what kind of image it is, sends it to the right
**DeiT** disease model, explains the prediction with **XAI** heat-maps, and writes one combined report.
**Diffusion models** generate synthetic training images for the classes that have too few examples.

```
                       ┌──────────────────────── Vision Agent ─────────────────────────┐
 input image ──► perceive (quality check) ──► route (DeiT-tiny: modality) ──► plan
                                                                                │
             ┌───────────────────────────────┬───────────────────────────────┘
             ▼                               ▼                               ▼
   Histopathology → Cancer head     Chest X-ray → Heart head        Fundus → Diabetes head
   (DeiT-S, BreakHis)               (DeiT-S, NIH cardiomegaly)      (DeiT-S, DeepDRiD DR)
             │  trained on real + diffusion-generated minority-class images  │
             └──────────► XAI: Attention Rollout + Grad-CAM heat-maps ◄─────┘
                                         │
                                         ▼
                 report.json + report.html (predictions, heat-maps, decision trace)
```

## Run the demo with the trained models (no training needed)

The trained models are too large for the repository. Download the four files attached
to the latest **GitHub Release** of this repository (`modality_deit_tiny.pt`,
`cancer_deit.pt`, `heart_deit.pt`, `diabetes_deit.pt`) into a folder named `checkpoints/`,
then follow `SETUP_NEW_SYSTEM.txt` (Windows and macOS) and run `python app.py`.
Results of all experiments are in [`results/comparison.md`](results/comparison.md).

## How the abstract maps to the code

| Abstract component | Code |
|---|---|
| Vision Agent coordinates detection | [src/agent/vision_agent.py](src/agent/vision_agent.py) |
| DeiT (ViT) extracts features and predicts each disease | [src/models/factory.py](src/models/factory.py), [src/training/train_classifier.py](src/training/train_classifier.py) |
| Diffusion models for limited / imbalanced data | [src/diffusion/train_diffusion.py](src/diffusion/train_diffusion.py), [generate.py](src/diffusion/generate.py), [fid.py](src/diffusion/fid.py) |
| Explainable AI highlights image regions | [src/xai/explainers.py](src/xai/explainers.py) |
| Combined final report | [src/agent/report.py](src/agent/report.py) |
| Baselines and metrics (Acc, P, R, F1, ROC-AUC) | [src/training/metrics.py](src/training/metrics.py), [src/evaluation/compare.py](src/evaluation/compare.py) |
| Explanation quality | [src/xai/evaluate_xai.py](src/xai/evaluate_xai.py) (deletion/insertion AUC, pointing game) |
| Computational efficiency | [src/evaluation/efficiency.py](src/evaluation/efficiency.py) (params, GFLOPs, latency) |
| Public datasets | [DATASETS.md](DATASETS.md) |

## 1. Install

Requires **Python 3.10 or newer**. The default `python` on this PC is 3.7, which is too old, so create the environment with `py -3.11`:
```bash
py -3.11 -m venv .venv            # Windows   (Linux/Mac: python3 -m venv .venv)
.venv\Scripts\activate            # Windows   (Linux/Mac: source .venv/bin/activate)
# install PyTorch with CUDA from https://pytorch.org/get-started/locally/ , e.g.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```
A GPU is strongly recommended. A free Kaggle or Colab T4 is enough; on a smaller GPU, reduce `batch_size` in `configs/config.yaml`.

## 2. Get the data

See **[DATASETS.md](DATASETS.md)** for the links, folder layout and licences.
```bash
python scripts/download_datasets.py --datasets breakhis deepdrid nih
python -m src.data.prepare
```

## 3. Run the pipeline step by step

```bash
# (a) modality router used by the agent
python -m src.training.train_classifier --task modality --model deit_tiny --epochs 3

# (b) baselines + proposed DeiT for each disease (repeat with --task heart / diabetes)
python -m src.training.train_classifier --task cancer --model resnet50
python -m src.training.train_classifier --task cancer --model efficientnet_b0
python -m src.training.train_classifier --task cancer --model vit
python -m src.training.train_classifier --task cancer --model deit

# (c) diffusion augmentation
python -m src.diffusion.train_diffusion --task cancer      # class-conditional DDPM (train split only)
python -m src.diffusion.generate --task cancer             # synthetic minority-class images
python -m src.diffusion.fid --task cancer                  # quality of synthetic images
python -m src.training.train_classifier --task cancer --model deit --use_synthetic

# (d) explainability evaluation
python -m src.xai.prepare_masks
python -m src.xai.evaluate_xai --task diabetes --checkpoint checkpoints/diabetes_deit.pt

# (e) results table for the thesis
python -m src.evaluation.compare           # -> results/comparison.md / .csv
```
Or run everything with `python scripts/run_experiments.py`. It skips any step whose output already exists.

Quick smoke test on a subset: add `--limit 500 --epochs 1` to any `train_classifier` command.

## 4. Use the agent

```bash
python -m src.agent.vision_agent --image path/to/chest_xray.png
python -m src.agent.vision_agent --image path/to/image.png --run_all_heads
python app.py                                 # web demo at http://127.0.0.1:7860
```
The agent uses `checkpoints/{cancer,heart,diabetes}_deit.pt` by default. To use the diffusion-augmented models instead, point it at the `*_deit_syn.pt` files under `agent.heads` in the config.

Output (`reports/<image>_<time>/`): `report.html`, `report.json`, `input.png`, and `<task>_attention_rollout.png` / `<task>_gradcam.png` heat-maps.

## 5. Experiments to report in the thesis

1. **Main comparison**, per disease: ResNet-50, EfficientNet-B0 and ViT-B/16 vs **DeiT-S**. Report accuracy, precision, recall, F1, ROC-AUC, sensitivity and specificity.
2. **Diffusion ablation:** DeiT vs **DeiT + synthetic data**. Look especially at recall and F1 of the minority class, and report FID for the synthetic images.
3. **Explanation quality:** Attention Rollout vs Grad-CAM vs random. Report deletion AUC (lower is better), insertion AUC (higher is better) and pointing-game hit rate.
4. **Efficiency:** parameters, GFLOPs and ms/image for every model. DeiT-S has about 22 M parameters vs about 86 M for ViT-B.
5. **Agent:** router accuracy (the `modality_deit_tiny` results) and end-to-end runtime per report.

## Good-practice notes (examiners check these)

- Splits are **patient-level** (BreakHis slide ID, NIH Patient ID), so no patient appears in both train and test.
- Synthetic images are added **only to the training split** and the diffusion model sees only training images. Validation and test sets are 100 % real.
- Model selection uses validation ROC-AUC, and the test set is used exactly once per run.
- Run important experiments with 2–3 different `seed` values and report mean ± std.
- This is a research prototype and not a medical device. The HTML report states this.

## Project structure

```
configs/config.yaml          all settings (datasets, models, training, diffusion, agent)
scripts/                     dataset download + full experiment runner
src/data/                    dataset preparation (patient-level splits) and loaders
src/models/                  DeiT / baselines via timm
src/training/                training loop and metrics
src/diffusion/               DDPM training, DDIM sampling, FID
src/xai/                     Attention Rollout, Grad-CAM, explanation metrics
src/agent/                   Vision Agent + HTML report
src/evaluation/              efficiency + comparison tables
app.py                       Gradio demo
```
