# NeuroAssist AI — Brain MRI Review Assistant (Data Pipeline)

**Member 1 Deliverable:** Dataset engineering, exploratory data analysis, cleaning, leakage-free splitting, preprocessing, augmentation, PyTorch `Dataset`/`DataLoader` packaging, and automated validation for the organizer-provided **`Mars-Shot-X-Dataset-`** brain MRI dataset.

> **Clinical Scope Note:** This repository contains **only** the data preparation pipeline (no model training, frontend, or backend modules). Any AI model trained on this dataset is strictly a research/decision-support prototype, not a clinical diagnostic tool.

---

## Project Overview & Member 1 Responsibilities

NeuroAssist AI assists radiologists by flagging potentially abnormal brain MRI slices (`Normal` vs `Potentially Abnormal`) and classifying them into four categories:

| Class Name | 4-Class Label | Binary Flag | Meaning |
| --- | ---: | ---: | --- |
| `Glioma` | `0` | `1` | Potentially Abnormal (Tumor) |
| `Meningioma` | `1` | `1` | Potentially Abnormal (Tumor) |
| `No Tumor` | `2` | `0` | Normal |
| `Pituitary` | `3` | `1` | Potentially Abnormal (Tumor) |

Member 1 responsibilities completed here:
1. Reproducible Windows virtual environment setup and pinned `requirements.txt`
2. Safe dataset extraction (`Zip Slip` protected) or non-destructive ingestion into `dataset/raw/`
3. Exploratory Data Analysis in `data_pipeline/dataset_analysis.ipynb`
4. Automated cleaning (Pillow + OpenCV corruption check, SHA-256 exact dedup, `pHash` near-dup clustering, conflicting-label exclusion)
5. Consistent label encoding (`class_mapping.json`)
6. Stratified, duplicate-group-aware `70% / 15% / 15%` split (`seed=42`)
7. ResNet18-ready aspect-ratio-preserving preprocessing (`preprocessing_config.json`) & conservative train-only augmentation
8. Windows-compatible PyTorch `BrainMRIDataset` and `DataLoader` factory
9. End-to-end automated validation suite & sample batch verification
10. Full documentation and reports

---

## Repository Structure

```text
NeuroAssist-AI/
├── dataset/
│   ├── raw/                  # Immutable copy of organizer dataset (git-ignored)
│   ├── processed/            # Clean 224x224 RGB letterboxed PNGs (git-ignored)
│   └── splits/
│       ├── train.csv         # 3,821 images (69.98%)
│       ├── validation.csv    #   820 images (15.02%)
│       └── test.csv          #   819 images (15.00%)
├── data_pipeline/
│   ├── __init__.py           # Package exports
│   ├── config.py             # Centralized relative paths & JSON config loaders
│   ├── extract_dataset.py    # Safe ZIP extraction / non-destructive raw copy & discovery
│   ├── dataset_analysis.ipynb# Executed EDA notebook with embedded plots
│   ├── clean_dataset.py      # Integrity checks, SHA-256/pHash dedup, processed PNG export
│   ├── split_dataset.py      # Stratified duplicate-group-aware 70/15/15 splitter
│   ├── preprocessing.py      # LetterboxResize, channel standardization, transforms
│   ├── data_loader.py        # BrainMRIDataset & Windows-safe DataLoader factory
│   └── validate_dataset.py   # 7-check automated validation suite + batch preview
├── reports/
│   ├── dataset_report.md     # Detailed dataset & cleaning audit report
│   ├── cleaning_report.csv   # Row-level audit log for all 5,712 raw files
│   ├── dataset_manifest.csv  # Clean manifest of all 5,460 kept images
│   ├── class_distribution.png
│   ├── dimension_distribution.png
│   ├── sample_mri_images.png
│   ├── sample_batch_preview.png
│   ├── eda_summary.json
│   ├── cleaning_summary.json
│   ├── dataset_statistics.json
│   └── validation_summary.json
├── class_mapping.json        # Canonical 4-class and binary label mappings
├── preprocessing_config.json # Image size, normalization, augmentation & split config
├── requirements.txt          # Pinned Python dependencies verified on Python 3.14
├── .gitignore                # Excludes .venv, raw/processed images, zips, checkpoints
└── README.md
```

### Purpose of Each Key File

- **`data_pipeline/config.py`**: Resolves every path dynamically relative to `NeuroAssist-AI/` (no hardcoded absolute paths) and loads `class_mapping.json` and `preprocessing_config.json`.
- **`data_pipeline/extract_dataset.py`**: Safely extracts `Mars-Shot-X-Dataset--main.zip` (blocking path traversal / Zip Slip attacks). If the organizer repository is already extracted (as `../Training/`), it copies the class folders into `dataset/raw/` without modifying any original files.
- **`data_pipeline/dataset_analysis.ipynb`**: Executable Jupyter Notebook analyzing class counts, imbalance ratios, encoded formats, channel modes, image dimensions, EXIF/filename patient ID audits, sample MRI grids, and distribution charts.
- **`data_pipeline/clean_dataset.py`**: Validates every image with both Pillow and OpenCV, computes SHA-256 and 8×8 perceptual hashes (`pHash`), removes redundant exact duplicates, excludes conflicting-label exact and near-duplicate clusters, logs every raw file in `reports/cleaning_report.csv`, writes `reports/dataset_manifest.csv`, and exports uniform `224×224` RGB letterboxed PNGs to `dataset/processed/`.
- **`data_pipeline/split_dataset.py`**: Assigns `near_dup_group_id` clusters deterministically (`seed=42`) to `train` (70%), `validation` (15%), and `test` (15%) while preserving per-class ratios and asserting zero cross-split leakage.
- **`data_pipeline/preprocessing.py`**: Defines `LetterboxResize`, `load_mri_image()` (`L` → `RGB` replication), `get_train_transforms()`, `get_eval_transforms()`, `preprocess_for_inference()`, and `denormalize_tensor()`.
- **`data_pipeline/data_loader.py`**: Defines `BrainMRIDataset` and `create_dataloaders()` with configurable `batch_size` (default `32`) and Windows-safe `num_workers=0` default.
- **`data_pipeline/validate_dataset.py`**: Executes 7 automated checks covering split counts, exact/near-duplicate cross-split leakage, label encoding, image readability/shape, raw-vs-processed transform consistency, DataLoader tensor statistics, and deterministic eval transforms, then saves `reports/sample_batch_preview.png`.

---

## Dataset Description & Verified Analysis Results

The organizer repository contains only the `Training/` folder with four categories:

| Category | Raw Count | Share (%) | Exact Dup Removed | Conflicting Near-Dup Excluded | Clean Kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| Glioma | 1,321 | 23.13% | 0 | 37 | **1,284** |
| Meningioma | 1,339 | 23.44% | 6 | 20 | **1,313** |
| No Tumor | 1,595 | 27.92% | 173 | 4 | **1,418** |
| Pituitary | 1,457 | 25.51% | 12 | 0 | **1,445** |
| **Total** | **5,712** | **100.00%** | **191** | **61** | **5,460** |

Key verified EDA findings:
- **Corrupted images:** `0` (all 5,712 images decoded cleanly in both Pillow and OpenCV)
- **Extensions vs actual format:** All 5,712 files carry `.jpg`, but **5,707** are JPEG-encoded and **5** are PNG-encoded
- **Mixed channels:** `RGB` (3,236), `L` (2,472), `RGBA` (3), `P` (1)
- **Mixed resolutions:** `382` unique resolutions (width `150–1920` px, height `168–1446` px, median `512×512`)
- **Imbalance:** Raw 4-class ratio = `1.21x` (clean = `1.13x`); raw binary Tumor vs No Tumor ratio = `2.58x` (clean = `2.85x`: `4,042` vs `1,418`)
- **EXIF metadata:** Present in `22` files (editor software/orientation/timestamps only — no patient IDs)

See [`reports/dataset_report.md`](reports/dataset_report.md) for the complete audit and embedded-plot references.

---

## Cleaning Methodology

1. **Dual-library integrity check:** Every file is checked for non-zero size, Pillow `verify()` + `load()`, valid dimensions, non-constant pixel check, and OpenCV `cv2.imdecode()`.
2. **Exact deduplication (SHA-256):** Found `148` same-class duplicate groups (`191` extra copies removed, mostly in `No Tumor`: `173`). `0` exact conflicting-label groups found.
3. **Near-duplicate clustering (`pHash`, 8×8, Hamming ≤ 4):** Vectorized pairwise comparison over the `5,521` unique-byte images found:
   - `3,176` same-class near-duplicate pairs grouped into `709` multi-image clusters (largest size: `18`) — kept together during splitting.
   - `22` conflicting-label near-duplicate pairs forming `13` connected components (`61` images excluded to prevent label noise).
4. **Non-destructive:** Original files inside `../Training/` and `dataset/raw/` are never modified or deleted.

---

## Preprocessing & Augmentation Methodology

Configured centrally in [`preprocessing_config.json`](preprocessing_config.json):

- **Channel standardization:** `ImageOps.exif_transpose()` → `.convert("L")` → `.convert("RGB")` (consistent 3-channel MRI intensity for ResNet18 regardless of mixed `L`/`RGB`/`RGBA`/`P` inputs).
- **Aspect-ratio-preserving resize:** `LetterboxResize((224, 224), fill=0, interpolation=BILINEAR)` scales the longest side to `224` px and symmetrically zero-pads the shorter side on black (`0`) so brain and tumor geometry is not stretched.
- **Tensor conversion & normalization:** Scales uint8 `[0, 255]` → `[0.0, 1.0]` (`ToTensor()`) and normalizes with ImageNet statistics for pretrained ResNet18:
  - `mean = [0.485, 0.456, 0.406]`
  - `std  = [0.229, 0.224, 0.225]`
- **Consistency:** Validation, testing, and single-image inference (`preprocess_for_inference()`) use the exact same deterministic `get_eval_transforms()` pipeline. Verified max tensor difference between raw `.jpg` and processed `.png` inputs is `0.0`.
- **Conservative training-only augmentation (`get_train_transforms()`):**
  - Random rotation: `±10°`
  - Random translation: `±5%` (both axes), fill `0`
  - Mild brightness jitter: `±10%`
  - Mild contrast jitter: `±10%`
  - **Explicitly disabled:** horizontal flips, vertical flips, shearing, random cropping (to preserve anatomical laterality and lesion borders).

---

## Dataset Splitting & Data Leakage Prevention

- **Target ratio:** `70%` Train / `15%` Validation / `15%` Test with **`random_seed = 42`**.
- **Actual split sizes:**
  - `dataset/splits/train.csv`: **3,821** (`69.98%`) — 2,453 groups (`Glioma`: 899, `Meningioma`: 919, `No Tumor`: 992, `Pituitary`: 1,011)
  - `dataset/splits/validation.csv`: **820** (`15.02%`) — 756 groups (`Glioma`: 193, `Meningioma`: 197, `No Tumor`: 213, `Pituitary`: 217)
  - `dataset/splits/test.csv`: **819** (`15.00%`) — 755 groups (`Glioma`: 192, `Meningioma`: 197, `No Tumor`: 213, `Pituitary`: 217)
- **Leakage prevention verified automatically:**
  - `0` overlapping `image_id` across splits
  - `0` overlapping `sha256` exact hashes across splits
  - `0` overlapping `near_dup_group_id` clusters across splits
  - `0` cross-split image pairs with `pHash` Hamming distance ≤ `4`
- **Hold-out discipline:** `dataset/splits/test.csv` is kept strictly separate from training and hyperparameter tuning.

---

## Windows Installation & Execution Commands

Verified on **Windows 10/11** with **Python 3.14.0**. (If `py` reports `No installed Pythons found!`, invoke `python` directly or use its full executable path.)

```powershell
# 1. Enter project directory
cd NeuroAssist-AI

# 2. Check Python version and create virtual environment
python --version
python -m venv .venv

# 3. Activate virtual environment (PowerShell)
.\.venv\Scripts\Activate.ps1

# 4. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 5. Verify library imports
python -c "import numpy, pandas, cv2, PIL, matplotlib, seaborn, sklearn, torch, torchvision, imagehash; print('ALL IMPORTS OK')"
```

> **Note for Member 2 (GPU training):** `requirements.txt` installs standard PyTorch (`torch==2.16.0+cpu` in this environment, sufficient for data engineering). If you train on an NVIDIA GPU, install the matching CUDA build from https://pytorch.org/get-started/locally/.

### Run the Complete Pipeline End-to-End

```powershell
cd NeuroAssist-AI
.\.venv\Scripts\Activate.ps1

# Step 1: Extract ZIP (or copy already-extracted ../Training/) into dataset/raw/
python -m data_pipeline.extract_dataset
# Or with an explicit ZIP path:
# python -m data_pipeline.extract_dataset --zip-path "..\Mars-Shot-X-Dataset--main.zip"

# Step 2: Run Exploratory Data Analysis notebook
python -m jupyter nbconvert --to notebook --execute --inplace data_pipeline/dataset_analysis.ipynb

# Step 3: Clean dataset, deduplicate, group near-dups & export 224x224 PNGs
python -m data_pipeline.clean_dataset

# Step 4: Create stratified, duplicate-group-aware 70/15/15 CSV splits
python -m data_pipeline.split_dataset

# Step 5: Smoke-test DataLoaders
python -m data_pipeline.data_loader

# Step 6: Run full 7-check automated validation suite
python -m data_pipeline.validate_dataset
```

---

## Dataset Limitations

- **No patient identifiers:** Filenames and EXIF headers contain no patient IDs, so **patient-level independence across splits cannot be guaranteed**. Visually distinct slices from the same patient may still span splits.
- **No external test set in repository:** Only `Training/` exists in the organizer repo, so the test split (`819` images) is carved from that pool.
- **Visual/protocol heterogeneity:** Some `No Tumor` images come from tightly cropped/differently contrasted sources compared with tumor classes (`512×512`). Evaluate with saliency/Grad-CAM checks to rule out shortcut learning.
- **Binary imbalance (`2.85:1`):** Consider class weights (`pos_weight` / `CrossEntropyLoss(weight=...)`) and track recall/sensitivity & PR-AUC alongside accuracy.
- **No 3D volumetric/DICOM metadata:** 2D raster slices lack voxel spacing and sequence tags (T1/T2/FLAIR/T1ce).

---

## Instructions for Member 2 (Using the DataLoaders)

Import `create_dataloaders` directly from `data_pipeline.data_loader` (run from `NeuroAssist-AI/`):

```python
from data_pipeline.data_loader import create_dataloaders

# Create Windows-safe DataLoaders (default batch_size=32, num_workers=0)
train_loader, val_loader, test_loader = create_dataloaders(
    batch_size=32,
    num_workers=0,      # Increase inside `if __name__ == "__main__":` if desired
    use_processed=True, # Loads clean 224x224 PNGs from dataset/processed/
    seed=42,
)

for batch in train_loader:
    images = batch["image"]               # torch.FloatTensor (B, 3, 224, 224), ImageNet-normalized
    class_labels = batch["label"]         # torch.LongTensor  (B,) in {0, 1, 2, 3}
    binary_labels = batch["binary_label"] # torch.LongTensor  (B,) in {0, 1}
    image_ids = batch["image_id"]         # list[str] of length B
    break
```

For single-image inference on a new raw MRI upload, reuse the exact deterministic preprocessing:

```python
from data_pipeline.preprocessing import preprocess_for_inference

input_tensor = preprocess_for_inference("path/to/new_mri.jpg")  # shape (1, 3, 224, 224)
```

- **Keep `test_loader` untouched** until final model evaluation after all architecture, loss, and threshold choices are frozen using `val_loader`.
- Remember: `train_loader` applies conservative random augmentations (`±10°` rotation, `±5%` translation, `±10%` brightness/contrast); `val_loader` and `test_loader` are strictly deterministic.
