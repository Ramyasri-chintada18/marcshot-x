# Member 3 Dependency Verification Report — NeuroAssist AI

**Review Date:** 2026-12-23  
**Workspace Root:** `C:\Users\purni\OneDrive\Desktop\mars\marcshot-x`  
**Counts:** PASS=`28` | WARNING=`1` | MISSING=`5` | FAIL=`0`

## Overall Readiness Status

> ### **STATUS: `READY FOR MOCK DEVELOPMENT ONLY`**

- **Member 1 static dataset & configs:** Ready (`5,712` raw → `5,460` clean, `0` SHA-256 cross-split overlap).
- **Member 2 deep learning code:** Complete & syntax-verified (`cnn.py`, `resnet.py`, `train.py`, `validate.py`, `predict.py`, `flagging.py`, `gradcam.py`).
- **Member 2 trained weights & metrics:** **Not yet executed** (`brain_mri_model.pth` is a 0-byte placeholder; `training_history.json` is empty). Member 3 therefore runs in **clearly labeled MOCK development mode** until trained weights are produced — never presenting mock outputs as real model results.

## Detailed Check Matrix

| Member | Task Name | Expected File | Available | Execution Result | Status | Evidence | Issue | Recommended Correction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Member 1 | Raw dataset directory | `dataset/raw/Training` | Yes | Counted 5712 non-hidden files | **PASS** | Directory exists=True, file_count=5712. | None | None |
| Member 1 | Processed dataset directory | `dataset/processed` | Yes | Counted 5460 non-hidden files | **PASS** | Directory exists=True, file_count=5460. | None | None |
| Member 1 | Training split CSV | `dataset/splits/train.csv` | Yes | Present & non-stub | **PASS** | exists=True, size_bytes=908282. | None | None |
| Member 1 | Validation split CSV | `dataset/splits/validation.csv` | Yes | Present & non-stub | **PASS** | exists=True, size_bytes=199158. | None | None |
| Member 1 | Testing split CSV | `dataset/splits/test.csv` | Yes | Present & non-stub | **PASS** | exists=True, size_bytes=194017. | None | None |
| Member 1 | Cleaning script | `data_pipeline/clean_dataset.py` | Yes | Present & non-stub | **PASS** | exists=True, size_bytes=22771. | None | None |
| Member 1 | Preprocessing script | `data_pipeline/preprocessing.py` | Yes | Present & non-stub | **PASS** | exists=True, size_bytes=8139. | None | None |
| Member 1 | DataLoader script | `data_pipeline/data_loader.py` | Yes | Present & non-stub | **PASS** | exists=True, size_bytes=6405. | None | None |
| Member 1 | Validation script | `data_pipeline/validate_dataset.py` | Yes | Present & non-stub | **PASS** | exists=True, size_bytes=14319. | None | None |
| Member 1 | Class mapping config | `configs/class_mapping.json` | Yes | Present & non-stub | **PASS** | exists=True, size_bytes=853. | None | None |
| Member 1 | Preprocessing config | `configs/preprocessing_config.json` | Yes | Present & non-stub | **PASS** | exists=True, size_bytes=2135. | None | None |
| Member 1 | Dataset report | `reports/dataset_report.md` | Yes | Present & non-stub | **PASS** | exists=True, size_bytes=9089. | None | None |
| Member 1 | Cleaning audit CSV | `reports/cleaning_report.csv` | Yes | Present & non-stub | **PASS** | exists=True, size_bytes=1609717. | None | None |
| Member 1 | Dataset manifest CSV | `reports/dataset_manifest.csv` | Yes | Present & non-stub | **PASS** | exists=True, size_bytes=1264972. | None | None |
| Member 1 | Dataset statistics JSON | `reports/dataset_statistics.json` | Yes | Present & non-stub | **PASS** | exists=True, size_bytes=5442. | None | None |
| Member 1 | Member 1 verification report (MD) | `reports/member1_verification.md` | Yes | Present & non-stub | **PASS** | exists=True, size_bytes=3933. | None | None |
| Member 1 | Member 1 verification report (JSON) | `reports/member1_verification.json` | Yes | Present & non-stub | **PASS** | exists=True, size_bytes=6863. | None | None |
| Member 1 | Cleaning, splits, leakage & limitations audit | `reports/member1_verification.json` | Yes | static_checks_passed=True, runtime_dataloader_verified=True | **PASS** | readiness_status='READY FOR TRAINING', clean_rows=5460, overlaps=0. | None | None |
| Member 1 | Independent SHA-256 cross-split leakage check | `dataset/splits/{train,validation,test}.csv` | Yes | Executed: overlap=0, rows=(3821, 820, 819) | **PASS** | train=3821, val=820, test=819, exact_sha256_overlap=0. | None | None |
| Member 2 | Dataset verifier script | `ml_model/verify_dataset.py` | Yes | Present & implemented | **PASS** | exists=True, size_bytes=25569. | None | None |
| Member 2 | Baseline CNN architecture | `ml_model/models/cnn.py` | Yes | Present & implemented | **PASS** | exists=True, size_bytes=2518. | None | None |
| Member 2 | ResNet18 architecture | `ml_model/models/resnet.py` | Yes | Present & implemented | **PASS** | exists=True, size_bytes=2902. | None | None |
| Member 2 | Training script | `ml_model/train.py` | Yes | Present & implemented | **PASS** | exists=True, size_bytes=15351. | None | None |
| Member 2 | Validation script | `ml_model/validate.py` | Yes | Present & implemented | **PASS** | exists=True, size_bytes=10296. | None | None |
| Member 2 | Prediction module | `ml_model/predict.py` | Yes | Present & implemented | **PASS** | exists=True, size_bytes=9906. | None | None |
| Member 2 | Abnormality flagging module | `ml_model/flagging.py` | Yes | Present & implemented | **PASS** | exists=True, size_bytes=5980. | None | None |
| Member 2 | Grad-CAM module | `ml_model/gradcam.py` | Yes | Present & implemented | **PASS** | exists=True, size_bytes=9290. | None | None |
| Member 2 | Model config JSON | `configs/model_config.json` | Yes | Present & implemented | **PASS** | exists=True, size_bytes=1922. | None | None |
| Member 2 | Trained model weights | `ml_model/weights/brain_mri_model.pth` | No | NOT TRAINED (size=0 B placeholder/missing) | **MISSING** | exists=False, size_bytes=0. | Model has not been trained yet (0-byte placeholder or missing). | Execute Member 2 training in Colab/Kaggle GPU or local CUDA venv and place brain_mri_model.pth here. |
| Member 2 | Training history JSON | `ml_model/training_history.json` | No | Empty stub (0 B) | **MISSING** | exists=False, size_bytes=0. | No training execution recorded yet. | Generated automatically by `python -m ml_model.train`. |
| Member 2 | Training report | `reports/training_report.md` | No | Not generated yet | **MISSING** | exists=False, size_bytes=0. | Validation/comparison scripts have not yet been executed on trained weights. | Run `ml_model.validate` and `ml_model.compare_models` after training. |
| Member 2 | Model comparison CSV | `reports/model_comparison.csv` | No | Not generated yet | **MISSING** | exists=False, size_bytes=0. | Validation/comparison scripts have not yet been executed on trained weights. | Run `ml_model.validate` and `ml_model.compare_models` after training. |
| Member 2 | Validation metrics JSON | `reports/validation_metrics.json` | No | Not generated yet | **MISSING** | exists=False, size_bytes=0. | Validation/comparison scripts have not yet been executed on trained weights. | Run `ml_model.validate` and `ml_model.compare_models` after training. |
| Member 2 | Model metadata & validation-selected threshold | `configs/model_config.json` | Yes | status='untrained_pending_execution', selected_threshold=None | **WARNING** | pretrained=False, status=untrained_pending_execution, metrics_present=False. | Model is untrained; selected_threshold and validation_metrics are null. | Populate automatically by running `ml_model.compare_models` after training. |
