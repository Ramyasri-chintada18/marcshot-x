# NeuroAssist AI — Model Training & Mock Output Audit

**Audit Date:** 2026-12-24  
**Workspace:** `c:\Users\Akshaya\OneDrive\Desktop\MarsShot\marcshot-x`  
**Overall Classification:** **`TRAINING PARTIALLY COMPLETED`** *(logs from a prior 10-epoch Baseline CNN CPU run exist, **but** no trained `.pth` weight files and no MRI image files exist in this local workspace)*

---

## 1. Root Cause of `"DEVELOPMENT MOCK OUTPUT"` in Patient Dashboard

1. `backend/.env` has **`MOCK_MODE=true`** (and no root `.env` exists).
2. `ml_model/weights/brain_mri_model.pth` is **`0` bytes** (empty placeholder).
3. No trained `.pth` checkpoints exist anywhere in the repository.
4. Consequently:
   - `backend/services/model_service.py` (line 333) invokes `_mock_predict()` (`model_version="MOCK-DEV-ONLY"`, `is_mock=True`).
   - `backend/services/gradcam_service.py` (line 123) invokes `_save_mock_heatmap()` (`"MOCK ATTENTION"`).
   - `backend/services/summary_service.py` (line 254) invokes `_generate_mock_summary()`.
   - `backend/routes/patient_routes.py` prepends `"[DEVELOPMENT MOCK OUTPUT — trained model weights are not yet loaded; these scores and text are simulated for prototype demonstration only.] "`.
   - `frontend/src/pages/patient/PatientDashboard.jsx` displays the **`DEMO / MOCK AI`** badge.

> **Important:** `MOCK_MODE` was **NOT** disabled and mock warnings were **NOT** removed because real trained weights and `GROQ_API_KEY` are currently unavailable in this workspace.

---

## 2. Checkpoint & Artifact Verification (`ml_model/weights/` & `reports/`)

| File | Exists | Size | Status |
| --- | --- | --- | --- |
| `ml_model/weights/baseline_cnn.pth` | **No** | — | Missing |
| `ml_model/weights/best_model.pth` | **No** | — | Missing |
| `ml_model/weights/brain_mri_model.pth` | Yes | **`0` bytes** | Empty placeholder (invalid for inference) |
| `ml_model/weights/baseline_cnn_resume.pth` | **No** | — | Missing |
| `ml_model/weights/resnet18_resume.pth` | **No** | — | Missing |
| `ml_model/weights/baseline_cnn_done.json` | Yes | `1,827` bytes | Records completed 10-epoch CPU run from another environment |
| `ml_model/training_history.json` | Yes | `2,047` bytes | Records `baseline_cnn` history only (no `resnet18`) |
| `reports/training_report.md` | **No** | — | Missing |
| `reports/model_comparison.csv` | **No** | — | Missing |
| `reports/validation_metrics.json` | **No** | — | Missing |
| `reports/test_metrics.json` | **No** | — | Missing |

### Prior Baseline CNN Run Recorded in `baseline_cnn_done.json`
*(Historical JSON metadata only — checkpoint file `.pth` is NOT present locally to load or verify.)*
- **Model:** `baseline_cnn` (`pretrained: false`, `seed: 42`, `batch_size: 32`, `lr: 0.001`, `dropout: 0.3`)
- **Environment recorded:** `cpu`, `torch_version: 2.16.0+cpu`, `cuda_available: false`
- **Epochs completed:** `10 / 10` (`training_time_sec: 3469.55` ≈ 57.8 min)
- **Best epoch:** `9`
- **Best validation accuracy:** `0.831707` (`83.17%`)
- **Best validation macro F1-score:** `0.830212`
- **Best validation loss:** `0.432381`
- **ResNet18 training status:** **Not started / no history or checkpoint present.**

---

## 3. Dataset Verification (`dataset/`)

### Split CSV Integrity (Verified)
| Split | Rows | Glioma | Meningioma | No Tumor | Pituitary | Missing `processed_path` Files |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train.csv` | `3,821` | `899` | `919` | `992` | `1,011` | **`3,821` (100% missing)** |
| `validation.csv` | `820` | `193` | `197` | `213` | `217` | **`820` (100% missing)** |
| `test.csv` | `819` | `192` | `197` | `213` | `217` | **`819` (100% missing)** |
| **Total** | **`5,460`** | **`1,284`** | **`1,313`** | **`1,418`** | **`1,445`** | **`5,460` (100% missing)** |

- **Exact SHA-256 overlap recorded in CSVs:** `train∩val = 0`, `train∩test = 0`, `val∩test = 0`.
- **Near-duplicate group overlap recorded in CSVs:** `train∩val = 0`, `train∩test = 0`, `val∩test = 0`.
- **Actual MRI image files on disk inside `dataset/`:** **`0`** (only `.gitkeep` and the three `.csv` split manifests are present).
- **Patient-level independence:** Cannot be established because the organizer dataset has no patient identifiers.

---

## 4. Verified Local Hardware & Environment

| Component | Verified Value |
| --- | --- |
| **GPU** | `Intel(R) UHD Graphics` (`2 GB` shared, driver `32.0.101.7088`) — **No NVIDIA GPU / No CUDA / `nvidia-smi` not installed** |
| **CPU** | `13th Gen Intel(R) Core(TM) i5-13420H` |
| **RAM** | `15.67 GB` |
| **Python (`.venv`)** | `3.11.9` |
| **Installed ML/LLM packages** | `torch`: **NOT installed**, `torchvision`: **NOT installed**, `groq`: **NOT installed**, `scikit-learn`: **NOT installed**, `pandas`: **NOT installed**, `matplotlib`: **NOT installed** |
| **LLM Credentials (`backend/.env`)** | `GEMINI_API_KEY`: empty, `GROQ_API_KEY`: **not set**, `LLM_API_KEY`: **not set** |

---

## 5. Exact Blockers Preventing Real Training & Real AI Inference Right Now

1. **Missing dataset images (`0 / 5,460` files present locally):** Neither training nor validation/test evaluation nor smoke testing can run until `dataset/processed/` (or the organizer dataset zip) is placed in this workspace.
2. **Missing trained model weights:** `ml_model/weights/baseline_cnn.pth`, `best_model.pth`, and a non-empty `brain_mri_model.pth` are absent.
3. **Missing Python ML & LLM packages:** `torch`, `torchvision`, `scikit-learn`, `pandas`, `matplotlib`, and `groq` are not installed in `.venv`.
4. **No NVIDIA GPU / CUDA on this laptop:** Local CPU training of Baseline CNN (10 epochs) takes ~58 minutes and ResNet18 (20 epochs from scratch) takes several hours on CPU. Using an existing trained checkpoint or GPU environment (e.g., Colab/Kaggle T4 GPU or the teammate's RTX 3050 machine) is strongly recommended.
5. **Missing `GROQ_API_KEY`:** Real Groq (`openai/gpt-oss-120b`) summary generation and LLM-as-Judge evaluation require a valid `GROQ_API_KEY` inside local gitignored `backend/.env`.

---

## 6. Actions Required to Switch from Mock AI to Real AI

1. **Provide the dataset images and/or trained weights:**
   - Option A *(Fastest)*: Copy the trained `brain_mri_model.pth` (+ `baseline_cnn.pth`, `best_model.pth`, `configs/model_config.json`, `reports/validation_metrics.json`, `reports/model_comparison.csv`) from the teammate's machine or Colab/Kaggle results ZIP into this repo.
   - Option B *(Train locally or on Colab)*: Extract the organizer dataset (`dataset/processed/` & `dataset/raw/`), run `ml_model/notebooks/resnet_training.ipynb` on a T4 GPU (recommended ~10–15 min) or approve installing CPU `torch`/`torchvision` to run `python -m ml_model.train_local_cpu`.
2. **Install runtime inference & Groq dependencies in `.venv`:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install torch torchvision groq scikit-learn pandas matplotlib
   ```
3. **Configure Groq in local `backend/.env`:**
   ```env
   LLM_PROVIDER=groq
   GROQ_API_KEY=<your_real_groq_api_key>
   GROQ_MODEL=openai/gpt-oss-120b
   LLM_MODEL=openai/gpt-oss-120b
   MOCK_MODE=false
   MODEL_PATH=ml_model/weights/brain_mri_model.pth
   ```
4. **Restart the FastAPI backend** and verify `GET /api/v1/health` reports `mock_mode: false`, `model.available: true`, `gradcam.available: true`, and `summary_generator.available: true`.
