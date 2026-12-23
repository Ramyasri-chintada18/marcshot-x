# Member 1 Dataset Verification Report — NeuroAssist AI

**Review Date:** 2026-12-23  
**Workspace Root:** `C:\Users\purni\OneDrive\Desktop\mars\marcshot-x`  
**Authoritative Layout:** Merged monorepo (`dataset/`, `data_pipeline/`, `configs/`, `reports/`)

## Final Dataset Readiness Status

> ### **STATUS: `READY FOR TRAINING`**

## Verification Matrix

| # | Task Name | Status | Evidence | Issue | Recommendation |
| ---: | --- | --- | --- | --- | --- |
| 1 | Required monorepo files and folders | **PASS** | All 16 required Member 1 directories, scripts, manifests, configs, and reports exist at root monorepo paths. | None | None |
| 2 | Class mapping consistency | **PASS** | Validated configs\class_mapping.json: idx_to_api_key={'0': 'glioma', '1': 'meningioma', '2': 'notumor', '3': 'pituitary'}, binary_mapping={'Glioma': 1, 'Meningioma': 1, 'No Tumor': 0, 'Pituitary': 1}. | None | None |
| 3 | Preprocessing configuration completeness | **PASS** | image_size=[224, 224], input_channels=3, normalization=imagenet_standardization, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]. | None | None |
| 4 | Raw dataset presence, readability & immutability | **PASS** | Verified 5712 images ({'glioma': 1321, 'meningioma': 1339, 'notumor': 1595, 'pituitary': 1457}); 0 corrupt via Pillow; 5521 unique SHA-256 (191 exact dups, 0 cross-class conflicts). Byte-for-byte vs Training/: 0 mismatches. | None | None |
| 5 | Processed images & disk hash integrity | **PASS** | All 5460 referenced raw & processed files exist; 0 SHA-256 mismatches; all processed PNGs are 224x224 RGB; 0/200 non-gray-replicated. | None | None |
| 6 | Split manifests, proportions & label validity | **PASS** | train=3821 (69.98%), val=820 (15.02%), test=819 (15.00%); 0 bad class/binary labels. | None | None |
| 7 | Cross-split leakage prevention | **PASS** | 0 overlap across all split pairs for sha256, group_id, image_id, raw_path, processed_path, and stored pHash Hamming <= 4. | None | None |
| 8 | Patient-level grouping audit | **WARNING** | Filename patterns contain sequential indices only (8 patterns); no patient IDs exist. | Patient-independent evaluation cannot be guaranteed across splits. | Document explicitly as a project limitation in training_report.md and README.md. |
| 9 | OpenCV decode check | **WARNING** | opencv-python (cv2) is not installed in the active environment. | OpenCV re-decode was skipped. | Install opencv-python (or run in Kaggle/Colab) to execute cv2 decode check. |
| 10 | Pixel-level pHash recomputation | **WARNING** | ImageHash is not installed in the active environment; stored pHash cross-split overlap was still checked (0 overlaps). | Pixel-level pHash recomputation was skipped. | Install ImageHash (or run in Kaggle/Colab) to verify stored hashes. |
| 11 | Live PyTorch DataLoader & determinism check | **PASS** | train_batch=(8, 3, 224, 224), dtype=torch.float32, finite=True, min=-2.1179, max=2.2043, eval_deterministic=True. | None | None |

## Split Summary

| Split | Images | Share | Unique Groups | Glioma (0) | Meningioma (1) | No Tumor (2) | Pituitary (3) | Normal (0) | Abnormal (1) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 3821 | 69.98% | 2453 | 899 | 919 | 992 | 1011 | 992 | 2829 |
| Validation | 820 | 15.02% | 756 | 193 | 197 | 213 | 217 | 213 | 607 |
| Test | 819 | 15.00% | 755 | 192 | 197 | 213 | 217 | 213 | 606 |

## Key Limitations

- Individual 2D MRI slices only (no 3D DICOM/NIfTI volumes, voxel spacing, or sequence metadata).
- No patient identifiers exist in filenames or EXIF metadata; patient-independent evaluation cannot be guaranteed.
- Held-out `dataset/splits/test.csv` (819 images) must remain strictly untouched for independent evaluation by Member 4.
- Binary class imbalance (`4,042` abnormal vs `1,418` normal; `2.85:1`).
- Research prototype only; not clinically validated.
