# Run commands, week by week

Every command used to build this project, grouped by the phases of the 12-week plan.
All commands are run from the project folder (`D:\dieases test1`) in PowerShell.

**Where these come from.** The training commands below are copied from the pipeline log
`logs/experiments.log` (each line starting with `>>>`). The finish times are the times
the output files were saved. All experiments actually ran on **30 November 2026** through
one automated pipeline, not over 12 calendar weeks; the week labels show where each step
belongs in the plan.

To make the commands shorter, first activate the virtual environment once per terminal:

```powershell
.venv\Scripts\activate
```

(Without activating, write `.venv\Scripts\python` instead of `python`.)

---

## Week 1–2: Setup, datasets and data processing

### 1a. Create the Python environment (once)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

### 1b. Download the datasets

Needs a Kaggle API key in `C:\Users\<you>\.kaggle\kaggle.json` and the APTOS competition
rules accepted on Kaggle (see `DATASETS.md`).

```powershell
python scripts/download_datasets.py --datasets breakhis deepdrid   # cancer + diabetes (DeepDRiD from GitHub)
python scripts/download_datasets.py --datasets aptos               # diabetes (extra fundus images)
python scripts/download_datasets.py --datasets nih                 # heart, about 45 GB
```

IDRiD (lesion masks, used only in Week 9) is downloaded by hand from IEEE DataPort into
`data/raw/idrid/`, as described in `DATASETS.md`.

### 1c. Build the data tables and patient-level splits

```powershell
python -m src.data.prepare
```

Output: `data/processed/cancer.csv` (7,909 images, 81 patients),
`heart.csv` (17,776 images, 10,759 patients), `diabetes.csv` (5,662 images, 4,162 groups),
`modality.csv` (9,000 images for the router). No patient is in two splits.

### 1d. Make resized copies of all images (speeds up training)

```powershell
python -m src.data.cache
```

Output: `data/cache/320/` (images resized to 320 px).

---

## Week 3–4: Baseline CNN and ViT models

One command per model and disease. Settings (epochs, batch size, learning rate) come from
`configs/config.yaml`.

| Finished | Command |
|---|---|
| 08:29 | `python -m src.training.train_classifier --task cancer --model resnet50` |
| 08:42 | `python -m src.training.train_classifier --task cancer --model efficientnet_b0` |
| 09:01 | `python -m src.training.train_classifier --task cancer --model vit` |
| 11:38 | `python -m src.training.train_classifier --task heart --model resnet50` |
| 11:49 | `python -m src.training.train_classifier --task heart --model efficientnet_b0` |
| 12:30 | `python -m src.training.train_classifier --task heart --model vit` |
| 14:53 | `python -m src.training.train_classifier --task diabetes --model resnet50` |
| 15:08 | `python -m src.training.train_classifier --task diabetes --model efficientnet_b0` |
| 15:27 | `python -m src.training.train_classifier --task diabetes --model vit` |

Output for each: `checkpoints/<task>_<model>.pt` (trained model) and
`results/<task>_<model>.json` (every epoch + test results).

---

## Week 5–6: Proposed DeiT-S models

| Finished | Command |
|---|---|
| 09:12 | `python -m src.training.train_classifier --task cancer --model deit` |
| 12:49 | `python -m src.training.train_classifier --task heart --model deit` |
| 15:40 | `python -m src.training.train_classifier --task diabetes --model deit` |

Output: `checkpoints/cancer_deit.pt`, `heart_deit.pt`, `diabetes_deit.pt` (the models the
demo app uses) and their `results/*.json`.

---

## Week 7–8: Diffusion model, synthetic images and ablation

Four steps per disease: train the diffusion model, generate synthetic images for the
smaller class, measure image quality (FID), then retrain DeiT-S with the synthetic images.

### Cancer

| Finished | Command |
|---|---|
| 10:57 | `python -m src.diffusion.train_diffusion --task cancer` |
| | `python -m src.diffusion.generate --task cancer` (2,080 benign images) |
| 11:08 | `python -m src.diffusion.fid --task cancer` (FID 205.43) |
| 11:20 | `python -m src.training.train_classifier --task cancer --model deit --use_synthetic` |

The cancer diffusion training was started three times: the first two runs were stopped by a
GPU memory leak, which was fixed in `src/diffusion/train_diffusion.py` before the third run.

### Heart

| Finished | Command |
|---|---|
| 14:00 | `python -m src.diffusion.train_diffusion --task heart` |
| | `python -m src.diffusion.generate --task heart` (3,000 cardiomegaly images) |
| 14:15 | `python -m src.diffusion.fid --task heart` (FID 126.81) |
| 14:32 | `python -m src.training.train_classifier --task heart --model deit --use_synthetic` |

### Diabetes

| Finished | Command |
|---|---|
| 17:27 | `python -m src.diffusion.train_diffusion --task diabetes` |
| | `python -m src.diffusion.generate --task diabetes` (162 no-DR images) |
| 17:29 | `python -m src.diffusion.fid --task diabetes` |
| 17:47 | `python -m src.training.train_classifier --task diabetes --model deit --use_synthetic` |

Output: `checkpoints/diffusion_<task>/`, `data/synthetic/<task>/`, `results/fid_<task>.json`,
`checkpoints/<task>_deit_syn.pt`, `results/<task>_deit_syn.json`.

---

## Week 9: Explainable AI (XAI)

```powershell
python -m src.xai.prepare_masks
```

Builds `data/processed/xai_masks.csv` (IDRiD lesion masks). It had already been built
before the final pipeline run, so the log shows it as skipped.

| Finished | Command |
|---|---|
| 17:49 | `python -m src.xai.evaluate_xai --task cancer --checkpoint checkpoints/cancer_deit.pt` |
| 17:51 | `python -m src.xai.evaluate_xai --task heart --checkpoint checkpoints/heart_deit.pt` |
| 17:53 | `python -m src.xai.evaluate_xai --task diabetes --checkpoint checkpoints/diabetes_deit.pt` |

Output: `results/xai_<task>_deit.json` (deletion/insertion scores and pointing game for
Attention Rollout and Grad-CAM).

---

## Week 10: Router and agent

### Router (decides which disease model an image goes to)

| Finished | Command |
|---|---|
| 08:00 | `python -m src.training.train_classifier --task modality --model deit_tiny --epochs 3` |

This was the first model trained in the pipeline; it belongs to Week 10 in the plan.
Output: `checkpoints/modality_deit_tiny.pt`, `results/modality_deit_tiny.json`.

### Agent end-to-end check and demo

```powershell
python scripts/make_progress_reports.py     # also runs the agent on 60 test images per disease
python app.py                               # demo app, open http://127.0.0.1:7860
```

---

## Week 11–12: Final comparison and write-up

| Finished | Command |
|---|---|
| 17:53 | `python -m src.evaluation.compare` |

Output: `results/comparison.md` (all models side by side, with parameters, GFLOPs and
time per image).

```powershell
python scripts/make_progress_reports.py     # rebuilds all files in progress_reports/
```

---

## Everything in one command

All Week 1–12 training steps above (from 1c onwards) run in order with:

```powershell
python scripts/run_experiments.py
```

It skips any step whose output already exists, so it can be restarted after a crash.
Options: `--tasks diabetes` (one disease only), `--skip_diffusion`, `--skip_baselines`.
This is the command that produced `logs/experiments.log`.
