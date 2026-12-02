# Full project (uncompressed)

This folder is the complete working project **except the datasets**: code, results,
presentation, demo images and the trained models, as plain files (no zip).
It runs as it is: no separate model download needed for the demo.

## What is in this folder

| Folder / file | Contents |
|---|---|
| `src/`, `scripts/`, `configs/`, `app.py` | All code (agent, training, diffusion, XAI, demo app) |
| `checkpoints/` | 16 trained classifiers + 3 diffusion models (see below) |
| `results/` | All metrics: `comparison.md` has the main tables; FID and XAI scores as JSON |
| `presentation/` | The PowerPoint presentation and its two figures |
| `demo_samples/` | 6 held-out test images (2 per disease) |
| `SETUP_NEW_SYSTEM.txt` | Setup on Windows and macOS |
| `DATASETS.md` | Where to download the datasets (needed only to retrain) |

### Trained models in `checkpoints/`

- Router: `modality_deit_tiny.pt`
- Proposed DeiT-S: `cancer_deit.pt`, `heart_deit.pt`, `diabetes_deit.pt`
- DeiT-S trained with synthetic images: `*_deit_syn.pt`
- Baselines: `*_resnet50.pt`, `*_efficientnet_b0.pt`
- Diffusion models: `diffusion_cancer/`, `diffusion_heart/`, `diffusion_diabetes/` (with sample grids)

**Not in this folder:** the three ViT-B/16 baselines (`cancer_vit.pt`, `heart_vit.pt`,
`diabetes_vit.pt`, 343 MB each). GitHub does not accept files over 100 MB in a folder, so
they are attached to the [v1.0 release](https://github.com/Sravsi/mtech-major-project/releases/tag/v1.0).
Download them into `checkpoints/` only if you need the ViT baselines; the demo does not.

## Run the demo

1. Download this folder (repository page → **Code → Download ZIP**, then use the
   `full_project` folder inside it).
2. Follow `SETUP_NEW_SYSTEM.txt` to install Python 3.11 and the packages.
3. Run `python app.py` and open http://127.0.0.1:7860.

## Retrain

Download the datasets as described in `DATASETS.md` into `data/raw/`, then run
`python scripts/run_experiments.py`.

Research prototype: not a medical device and not for clinical diagnosis.
