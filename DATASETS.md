# Datasets: where to get them and where to put them

The framework uses **three public imaging datasets**, one per disease, plus an **optional fourth** (IDRiD) that is used only to score explanation quality.
All of them are free for academic use. Most need a free account, and some ask you to accept a licence first.

> **Why three datasets and not one?** No public dataset labels cancer, heart disease *and* diabetes on the same image.
> Each disease shows up in a different kind of image, so the Vision Agent first identifies the image type and then sends it to the matching DeiT disease model.
> Also avoid the UCI "Heart Disease" and "Pima Indians Diabetes" datasets: they are tables of numbers, not images.

## Summary

| Disease | Dataset | Image type | What is detected | Size | Folder to put it in |
|---|---|---|---|---|---|
| Cancer | **BreakHis** | Breast histopathology (microscope) | benign vs **malignant** tumour | 7,909 images, 82 patients, about 4 GB | `data/raw/breakhis/` |
| Heart disease | **NIH ChestX-ray14** | Chest X-ray | No Finding vs **Cardiomegaly** (enlarged heart) | 112,120 images, 30,805 patients, about 45 GB | `data/raw/nih_chestxray14/` |
| Diabetes | **DeepDRiD** (ISBI 2020, *Patterns* 2022) | Retinal fundus photo | No DR vs **Diabetic Retinopathy** | 2,000 images, 500 patients, about 2 GB | `data/raw/deepdrid/` |
| Diabetes | **APTOS 2019** (pooled with DeepDRiD) | Retinal fundus photo | No DR vs **Diabetic Retinopathy** | 3,662 images, about 9.5 GB | `data/raw/aptos2019/` |
| (XAI evaluation) | **IDRiD**, Segmentation part | Retinal fundus + lesion masks | Ground-truth lesion locations | 81 images, about 0.5 GB | `data/raw/idrid/` |

The cardiomegaly bounding boxes used for heart-disease XAI evaluation (`BBox_List_2017.csv`) are already included with NIH ChestX-ray14.

---

## 1. BreakHis (cancer)

- **Official page:** https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/
  (fill in the request form; a download link is emailed to you)
- **Kaggle mirror (easiest):** https://www.kaggle.com/datasets/ambarish/breakhis
- **Command:** `python scripts/download_datasets.py --datasets breakhis`
- **Citation:** Spanhol et al., *"A Dataset for Breast Cancer Histopathological Image Classification"*, IEEE TBME, 2016.

Expected layout (any nesting works, because the code searches for `SOB_*.png` files):
```
data/raw/breakhis/BreaKHis_v1/histology_slides/breast/
    benign/SOB/adenosis/SOB_B_A_14-22549AB/40X/SOB_B_A-14-22549AB-40-001.png
    malignant/SOB/ductal_carcinoma/...
```
The patient ID is read from the file name, so train and test never share a patient.

## 2. NIH ChestX-ray14 (heart disease)

- **Official (NIH Box):** https://nihcc.app.box.com/v/ChestXray-NIHCC
  - Download `Data_Entry_2017_v2020.csv`, `BBox_List_2017.csv` and the image archives `images_001.tar.gz` … `images_012.tar.gz`.
  - **Short on disk space or bandwidth?** Download only a few `images_0XX.tar.gz` parts (about 4 GB each). The code uses only the images it finds, but fewer parts means fewer cardiomegaly cases.
- **Kaggle mirror:** https://www.kaggle.com/datasets/nih-chest-xrays/data (a single download of about 45 GB)
- **Commands:**
  - Everything: `python scripts/download_datasets.py --datasets nih`
  - CSV files only: `python scripts/download_datasets.py --datasets nih_meta`
- **Citation:** Wang et al., *"ChestX-ray8: Hospital-scale Chest X-ray Database…"*, CVPR 2017.

Expected layout:
```
data/raw/nih_chestxray14/
    Data_Entry_2017.csv          (or Data_Entry_2017_v2020.csv)
    BBox_List_2017.csv
    images_001/images/00000001_000.png   (Kaggle)   or   images/00000001_000.png   (Box)
```
About 2,776 images are labelled Cardiomegaly, against about 60,000 "No Finding". This strong imbalance is exactly the problem the diffusion model addresses.

## 3. DeepDRiD, the Deep Diabetic Retinopathy Image Dataset (diabetes)

- **GitHub (free, no account, CC BY-SA 4.0):** https://github.com/deepdrdoc/DeepDRiD
- **Command:** `python scripts/download_datasets.py --datasets deepdrid` (needs `git`; it fetches only the regular fundus images)
  - Without git: download https://github.com/deepdrdoc/DeepDRiD/archive/refs/heads/master.zip and extract it into `data/raw/deepdrid/`.
- **Citation:** Liu et al., *"DeepDRiD: Diabetic Retinopathy — Grading and Image Quality Estimation Challenge"*, Patterns 3(6), 100512, 2022. https://doi.org/10.1016/j.patter.2022.100512
- Contents used: training (1,200), validation (400) and challenge-evaluation (400) regular fundus images. That is **2,000 images from 500 patients**, with 2 images of each eye per patient.
- Labels: DR grade per eye, where 0 = No DR, 1 = Mild, 2 = Moderate, 3 = Severe and 4 = Proliferative DR. The config sets `positive_min_grade: 1`, so any DR counts as positive.
- Patient IDs are included, so all four images of a patient go to the same split.

Expected layout:
```
data/raw/deepdrid/regular_fundus_images/
    regular-fundus-training/regular-fundus-training.csv
    regular-fundus-training/Images/1/1_l1.jpg
    regular-fundus-validation/...
    Online-Challenge1&2-Evaluation/Challenge1_labels.xlsx + Images/
```

### 3b. APTOS 2019 (diabetes, pooled with DeepDRiD by default)

- **Kaggle competition:** https://www.kaggle.com/competitions/aptos2019-blindness-detection
  - Accept the competition rules on the Rules tab first, otherwise downloading fails with 403.
- **Command:** `python scripts/download_datasets.py --datasets aptos` (about 9.5 GB)
- Uses `train.csv` + `train_images/`, which is 3,662 images. The competition's test set has no labels, so it is not used. APTOS has no patient IDs.
- Expected layout: `data/raw/aptos2019/train.csv` and `data/raw/aptos2019/train_images/<id_code>.png`

Under `tasks.diabetes.datasets` in the config, both datasets are listed and their images are pooled, about 5,660 images in total.
Each image keeps a `source` column, so you can report results per dataset. To use just one dataset, comment out the other line.

## 4. IDRiD (optional, for explanation-quality evaluation)

- **Official (IEEE DataPort, free account):** https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid
- Download **"A. Segmentation.zip"** and extract it to `data/raw/idrid/`:
```
data/raw/idrid/A. Segmentation/1. Original Images/a. Training Set/IDRiD_01.jpg
data/raw/idrid/A. Segmentation/2. All Segmentation Groundtruths/a. Training Set/1. Microaneurysms/IDRiD_01_MA.tif
```
- **Citation:** Porwal et al., *"Indian Diabetic Retinopathy Image Dataset (IDRiD)"*, Data, 2018.

These experts' lesion masks let you check whether the heat-maps point at real lesions (the "pointing game").

---

## Alternative datasets (to cite in the thesis or swap in later)

Each of these would need a small new `prepare_*` function in [src/data/prepare.py](src/data/prepare.py).

| Disease | Dataset | Link |
|---|---|---|
| Cancer | LC25000 (lung & colon histopathology) | https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images |
| Cancer | CBIS-DDSM (mammography) | https://www.cancerimagingarchive.net/collection/cbis-ddsm/ |
| Heart | CheXpert (Stanford, registration) | https://stanfordmlgroup.github.io/competitions/chexpert/ |
| Diabetes | EyePACS (Kaggle DR 2015, ~88 GB) | https://www.kaggle.com/competitions/diabetic-retinopathy-detection |
| Diabetes | BRSET (2024, PhysioNet credentialed access, includes patient diabetes labels) | https://physionet.org/content/brazilian-ophthalmological/ |
| Diabetes / hypertension | ODIR-5K | https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k |

LC25000 contains augmented copies of only 1,250 original images, so near-100 % accuracy on it is not meaningful. That is why BreakHis, which has patient IDs, is the default.

## After downloading

```bash
python -m src.data.prepare          # builds data/processed/{cancer,heart,diabetes,modality}.csv
python -m src.xai.prepare_masks     # optional: builds data/processed/xai_masks.csv
```
`prepare` prints how many images per class ended up in each split. Check these numbers before training.
