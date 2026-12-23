# Member 1 Completion Report — NeuroAssist AI

**Report Date:** 2026-12-23  
**Scope:** Data Engineering, Cleaning, Leakage-Free Splitting, Preprocessing & PyTorch `DataLoader`  
**Overall Member 1 Status:** **`COMPLETED`** *(Readiness: `READY FOR TRAINING`)*

---

## 1. Original vs Final Dataset Statistics (Verified From Disk)

| Metric | Count | Notes |
| --- | ---: | --- |
| Raw `glioma` | `1,321` | Matches organizer dataset (`0` corrupt) |
| Raw `meningioma` | `1,339` | Matches organizer dataset (`0` corrupt) |
| Raw `notumor` | `1,595` | Matches organizer dataset (`0` corrupt) |
| Raw `pituitary` | `1,457` | Matches organizer dataset (`0` corrupt) |
| **Total raw images** | **`5,712`** | `0` SHA-256 mismatches vs `Training/` |
| Exact SHA-256 duplicates removed | `191` | `5,521` unique exact-content files (`0` cross-class exact conflicts) |
| Conflicting near-duplicates excluded (`pHash ≤ 4`) | `61` | Logged in `reports/cleaning_report.csv` |
| **Final clean processed dataset** | **`5,460`** | All exact `224×224` `RGB` PNGs (`0` missing, `0` corrupt) |

### Final Split Manifests (`dataset/splits/`)

| Split | Images | Share | Unique Near-Dup Groups | Exact SHA-256 Overlap | Group Overlap | Stored `pHash ≤ 4` Cross-Split |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train.csv` | `3,821` | `69.98%` | `2,453` | `0` | `0` | `0` |
| `validation.csv` | `820` | `15.02%` | `756` | `0` | `0` | `0` |
| `test.csv` | `819` | `15.00%` | `755` | `0` | `0` | `0` |
| **Total** | **`5,460`** | **`100.00%`** | **`3,964`** | **`0`** | **`0`** | **`0`** |

- All **819 held-out testing images** (`dataset/splits/test.csv`) are strictly excluded from `NeuroAssist_Training_Package.zip` (`4,641` train+val PNGs only).

---

## 2. Final 12-Point Verification Summary

Executed `python -m ml_model.verify_dataset` (see [member1_verification.md](member1_verification.md)):

| Check | Status |
| --- | --- |
| Required monorepo files and folders | **PASS** |
| Class mapping consistency (`0=glioma, 1=meningioma, 2=notumor, 3=pituitary`) | **PASS** |
| Preprocessing configuration completeness (`224×224×3`, ImageNet norm, letterbox) | **PASS** |
| Raw dataset presence, readability & immutability | **PASS** |
| Processed images & disk SHA-256 integrity (`5,460` PNGs) | **PASS** |
| Split manifests, proportions & label validity | **PASS** |
| Cross-split leakage prevention (exact, group, ID, paths, stored `pHash ≤ 4`) | **PASS** |
| Live PyTorch `DataLoader` & deterministic eval transform check | **PASS** |
| Patient-level grouping audit | **WARNING** (no patient IDs exist in dataset) |
| OpenCV decode re-check | **WARNING** (`opencv-python` not installed in local CPU venv) |
| Pixel-level `pHash` recomputation | **WARNING** (`ImageHash` not installed in local CPU venv) |

---

## 3. Documented Limitations

- Individual 2D MRI slices only — no 3D DICOM/NIfTI volumes, voxel spacing, or MRI sequence metadata.
- **No patient identifiers exist** in filenames or EXIF metadata; **patient-independent evaluation cannot be guaranteed** across splits.
- Clean binary class imbalance (`4,042` abnormal vs `1,418` normal; `2.85:1`).
- No separate organizer external test set is present in this workspace (`test.csv` is an internal 15% split after deduplication/clustering).
