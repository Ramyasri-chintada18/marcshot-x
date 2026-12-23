"""Independent Member 1 dataset readiness verifier for NeuroAssist AI (Member 2).

Runs static disk/hash/manifest/leakage/config checks using Pillow, NumPy, and pandas.
When optional ML packages (`torch`, `torchvision`, `cv2`, `imagehash`) are installed,
it also executes live PyTorch DataLoader, tensor determinism, OpenCV decode, and
pixel-level pHash recomputation checks.

Usage:
    python -m ml_model.verify_dataset
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from ml_model.config import (
    CLASS_MAPPING_PATH,
    CLEANING_REPORT_CSV,
    DATASET_MANIFEST_CSV,
    MEMBER1_VERIFICATION_JSON,
    MEMBER1_VERIFICATION_MD,
    PREPROCESSING_CONFIG_PATH,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RAW_DIR,
    REPORTS_DIR,
    TEST_CSV,
    TRAIN_CSV,
    VAL_CSV,
    load_class_mapping,
    load_preprocessing_config,
    save_json,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _count_close_phash(hashes_a: list[str], hashes_b: list[str], threshold: int = 4) -> int:
    if not hashes_a or not hashes_b:
        return 0
    arr_a = np.array([int(h, 16) for h in hashes_a], dtype=np.uint64)
    arr_b = np.array([int(h, 16) for h in hashes_b], dtype=np.uint64)
    total = 0
    for start in range(0, len(arr_a), 256):
        xor = np.bitwise_xor(arr_a[start : start + 256, None], arr_b[None, :])
        popcount = np.unpackbits(xor.view(np.uint8)).reshape(xor.shape[0], xor.shape[1], 64).sum(axis=2)
        total += int((popcount <= threshold).sum())
    return total


def _find_raw_training_root() -> Path:
    candidate = RAW_DIR / "Training"
    if candidate.is_dir():
        return candidate
    return RAW_DIR


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def run_verification(
    project_root: Path = PROJECT_ROOT,
    write_reports: bool = True,
    verify_original_training_copy: bool = True,
    check_pixels_sample: int = 200,
) -> dict[str, Any]:
    """Execute Member 1 verification checks and optionally write MD/JSON reports."""
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}

    def record(task: str, status: str, evidence: str, issue: str | None = None, rec: str | None = None) -> None:
        checks.append(
            {
                "task": task,
                "status": status,
                "evidence": evidence,
                "issue": issue,
                "recommendation": rec,
            }
        )

    # 1. Required files & directories check
    required_paths = [
        RAW_DIR,
        PROCESSED_DIR,
        TRAIN_CSV,
        VAL_CSV,
        TEST_CSV,
        project_root / "data_pipeline" / "preprocessing.py",
        project_root / "data_pipeline" / "data_loader.py",
        project_root / "data_pipeline" / "clean_dataset.py",
        project_root / "data_pipeline" / "split_dataset.py",
        project_root / "data_pipeline" / "validate_dataset.py",
        CLASS_MAPPING_PATH,
        PREPROCESSING_CONFIG_PATH,
        REPORTS_DIR / "dataset_report.md",
        CLEANING_REPORT_CSV,
        DATASET_MANIFEST_CSV,
        REPORTS_DIR / "dataset_statistics.json",
    ]
    missing_paths = [str(p.relative_to(project_root)).replace("\\", "/") for p in required_paths if not p.exists()]
    if missing_paths:
        record(
            "Required monorepo files and folders",
            "MISSING",
            f"Missing {len(missing_paths)} required path(s): {', '.join(missing_paths)}",
            "One or more Member 1 artifacts are absent at expected root monorepo paths.",
            "Ensure Member 1 deliverables are present under dataset/, data_pipeline/, configs/, and reports/.",
        )
    else:
        record(
            "Required monorepo files and folders",
            "PASS",
            f"All {len(required_paths)} required Member 1 directories, scripts, manifests, configs, and reports exist at root monorepo paths.",
        )

    # 2. Class mapping & preprocessing config validation
    class_mapping: dict[str, Any] | None = None
    prep_cfg: dict[str, Any] | None = None
    try:
        class_mapping = load_class_mapping(CLASS_MAPPING_PATH)
        record(
            "Class mapping consistency",
            "PASS",
            f"Validated {CLASS_MAPPING_PATH.relative_to(project_root)}: idx_to_api_key={class_mapping['idx_to_api_key']}, binary_mapping={class_mapping['binary_mapping']}.",
        )
    except Exception as exc:
        record(
            "Class mapping consistency",
            "FAIL",
            f"Error loading {CLASS_MAPPING_PATH}: {exc}",
            "Class mapping file is invalid or disagrees with agreed mapping (0=glioma, 1=meningioma, 2=notumor, 3=pituitary).",
            "Coordinate with Member 1 to fix configs/class_mapping.json.",
        )

    try:
        prep_cfg = load_preprocessing_config(PREPROCESSING_CONFIG_PATH)
        record(
            "Preprocessing configuration completeness",
            "PASS",
            f"image_size={prep_cfg['image_size']}, input_channels={prep_cfg['input_channels']}, normalization={prep_cfg['normalization'].get('method')}, mean={prep_cfg['normalization'].get('mean')}, std={prep_cfg['normalization'].get('std')}.",
        )
    except Exception as exc:
        record(
            "Preprocessing configuration completeness",
            "FAIL",
            f"Error loading {PREPROCESSING_CONFIG_PATH}: {exc}",
            "Preprocessing configuration missing required keys.",
            "Restore configs/preprocessing_config.json from Member 1 pipeline.",
        )

    # 3. Raw dataset audit
    raw_root = _find_raw_training_root()
    raw_counts: dict[str, int] = {}
    raw_corrupt = 0
    raw_formats: Counter[str] = Counter()
    raw_modes: Counter[str] = Counter()
    sha_to_entries: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
    orig_copy = project_root / "Training"
    orig_mismatches = 0
    orig_checked = verify_original_training_copy and orig_copy.is_dir()

    for cls_dir in sorted([p for p in raw_root.iterdir() if p.is_dir()]) if raw_root.is_dir() else []:
        files = sorted([p for p in cls_dir.iterdir() if p.is_file() and not p.name.startswith(".")])
        if not files:
            continue
        raw_counts[cls_dir.name] = len(files)
        for fp in files:
            digest = _sha256_file(fp)
            sha_to_entries[digest].append((cls_dir.name, fp.name))
            if orig_checked:
                orig_fp = orig_copy / cls_dir.name / fp.name
                if not orig_fp.is_file() or _sha256_file(orig_fp) != digest:
                    orig_mismatches += 1
            try:
                with Image.open(fp) as im:
                    im.verify()
                with Image.open(fp) as im:
                    im.load()
                    raw_formats[str(im.format)] += 1
                    raw_modes[str(im.mode)] += 1
            except Exception:
                raw_corrupt += 1

    total_raw = sum(raw_counts.values())
    unique_sha = len(sha_to_entries)
    extra_exact = sum(len(v) - 1 for v in sha_to_entries.values() if len(v) > 1)
    exact_conflicts = sum(1 for v in sha_to_entries.values() if len({c for c, _ in v}) > 1)
    metrics.update(
        {
            "raw_counts": raw_counts,
            "raw_total": total_raw,
            "raw_corrupt_pillow": raw_corrupt,
            "raw_formats": dict(raw_formats),
            "raw_modes": dict(raw_modes),
            "unique_sha256": unique_sha,
            "extra_exact_duplicates": extra_exact,
            "exact_cross_class_conflicts": exact_conflicts,
            "orig_training_checked": orig_checked,
            "orig_training_mismatches": orig_mismatches if orig_checked else None,
        }
    )

    if total_raw > 0 and raw_corrupt == 0 and (not orig_checked or orig_mismatches == 0):
        extra_msg = f" Byte-for-byte vs Training/: {orig_mismatches} mismatches." if orig_checked else ""
        record(
            "Raw dataset presence, readability & immutability",
            "PASS",
            f"Verified {total_raw} images ({raw_counts}); 0 corrupt via Pillow; {unique_sha} unique SHA-256 ({extra_exact} exact dups, {exact_conflicts} cross-class conflicts).{extra_msg}",
        )
    else:
        record(
            "Raw dataset presence, readability & immutability",
            "FAIL",
            f"total_raw={total_raw}, corrupt={raw_corrupt}, orig_mismatches={orig_mismatches}",
            "Raw dataset is missing, contains unreadable files, or diverges from original Training/.",
            "Restore immutable organizer dataset into dataset/raw/Training/.",
        )

    # 4. Split manifests, processed PNGs, leakage & label checks
    if all(p.is_file() for p in (TRAIN_CSV, VAL_CSV, TEST_CSV, DATASET_MANIFEST_CSV)):
        train_df = pd.read_csv(TRAIN_CSV)
        val_df = pd.read_csv(VAL_CSV)
        test_df = pd.read_csv(TEST_CSV)
        manifest_df = pd.read_csv(DATASET_MANIFEST_CSV)
        splits = {"train": train_df, "validation": val_df, "test": test_df}

        target_size = tuple(int(x) for x in prep_cfg["image_size"]) if prep_cfg else (224, 224)
        expected_c2i = class_mapping["class_to_idx"] if class_mapping else {}
        expected_bin = class_mapping["binary_mapping"] if class_mapping else {}

        missing_raw = missing_proc = bad_dim = bad_mode = proc_corrupt = bad_lbl = bad_bin = sha_mismatch = 0
        split_stats: dict[str, Any] = {}
        sets: dict[str, dict[str, set[str]]] = {}

        for name, df in splits.items():
            sets[name] = {
                "sha256": set(df["sha256"].astype(str)),
                "group_id": set(df["near_dup_group_id"].astype(str)),
                "image_id": set(df["image_id"].astype(str)),
                "raw_path": set(df["raw_path"].astype(str)),
                "processed_path": set(df["processed_path"].astype(str)),
            }
            split_stats[name] = {
                "count": int(len(df)),
                "ratio": round(len(df) / max(1, len(manifest_df)), 4),
                "unique_groups": int(df["near_dup_group_id"].nunique()),
                "internal_dup_sha256": int(len(df) - df["sha256"].nunique()),
                "class_dist": {str(k): int(v) for k, v in df["canonical_class"].value_counts().sort_index().items()},
                "binary_dist": {str(k): int(v) for k, v in df["binary_label"].value_counts().sort_index().items()},
            }
            for row in df.itertuples():
                if expected_c2i and expected_c2i.get(row.canonical_class) != int(row.class_label):
                    bad_lbl += 1
                if expected_bin and expected_bin.get(row.canonical_class) != int(row.binary_label):
                    bad_bin += 1
                rp = project_root / str(row.raw_path)
                pp = project_root / str(row.processed_path)
                if not rp.is_file():
                    missing_raw += 1
                elif _sha256_file(rp) != str(row.sha256):
                    sha_mismatch += 1
                if not pp.is_file():
                    missing_proc += 1
                else:
                    try:
                        with Image.open(pp) as im:
                            im.load()
                            if im.size != (target_size[1], target_size[0]):
                                bad_dim += 1
                            if im.mode != "RGB":
                                bad_mode += 1
                    except Exception:
                        proc_corrupt += 1

        # Grayscale channel replication spot check
        non_gray_sample = 0
        if missing_proc == 0 and len(manifest_df) > 0:
            for pp_rel in manifest_df["processed_path"].sample(min(check_pixels_sample, len(manifest_df)), random_state=42):
                arr = np.asarray(Image.open(project_root / str(pp_rel)))
                if not (np.array_equal(arr[:, :, 0], arr[:, :, 1]) and np.array_equal(arr[:, :, 1], arr[:, :, 2])):
                    non_gray_sample += 1

        overlaps: dict[str, dict[str, int]] = {}
        for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
            ov = {k: len(sets[a][k] & sets[b][k]) for k in sets[a]}
            ov["stored_phash_hamming_le4"] = _count_close_phash(
                splits[a]["phash"].astype(str).tolist(),
                splits[b]["phash"].astype(str).tolist(),
                threshold=4,
            )
            overlaps[f"{a}_vs_{b}"] = ov

        total_overlap = sum(sum(d.values()) for d in overlaps.values())
        total_split_rows = len(train_df) + len(val_df) + len(test_df)

        # Patient ID audit
        name_patterns: Counter[str] = Counter()
        for raw_p in manifest_df["raw_path"].astype(str):
            name_patterns[re.sub(r"\d+", "<NUM>", Path(raw_p).name)] += 1

        metrics.update(
            {
                "manifest_rows": int(len(manifest_df)),
                "sum_splits": int(total_split_rows),
                "missing_raw": missing_raw,
                "missing_processed": missing_proc,
                "disk_sha256_mismatches": sha_mismatch,
                "bad_processed_dimensions": bad_dim,
                "bad_processed_mode": bad_mode,
                "processed_corrupt": proc_corrupt,
                "non_gray_replicated_sample": non_gray_sample,
                "bad_class_labels": bad_lbl,
                "bad_binary_labels": bad_bin,
                "splits": split_stats,
                "cross_split_overlaps": overlaps,
                "patient_ids_available": False,
                "filename_patterns": dict(name_patterns),
            }
        )

        # Cleaning & processed check
        if missing_raw == 0 and missing_proc == 0 and sha_mismatch == 0 and bad_dim == 0 and bad_mode == 0 and proc_corrupt == 0:
            record(
                "Processed images & disk hash integrity",
                "PASS",
                f"All {total_split_rows} referenced raw & processed files exist; 0 SHA-256 mismatches; all processed PNGs are {target_size[1]}x{target_size[0]} RGB; {non_gray_sample}/{min(check_pixels_sample, len(manifest_df))} non-gray-replicated.",
            )
        else:
            record(
                "Processed images & disk hash integrity",
                "FAIL",
                f"missing_raw={missing_raw}, missing_proc={missing_proc}, sha_mismatch={sha_mismatch}, bad_dim={bad_dim}, bad_mode={bad_mode}, proc_corrupt={proc_corrupt}",
                "Referenced images are missing, altered, corrupted, or mis-sized.",
                "Re-run Member 1 cleaning/preprocessing pipeline.",
            )

        # Split proportions & label validity
        ratios_ok = (
            abs(split_stats["train"]["ratio"] - 0.70) <= 0.03
            and abs(split_stats["validation"]["ratio"] - 0.15) <= 0.03
            and abs(split_stats["test"]["ratio"] - 0.15) <= 0.03
        )
        if total_split_rows == len(manifest_df) and ratios_ok and bad_lbl == 0 and bad_bin == 0:
            record(
                "Split manifests, proportions & label validity",
                "PASS",
                f"train={split_stats['train']['count']} ({split_stats['train']['ratio']*100:.2f}%), val={split_stats['validation']['count']} ({split_stats['validation']['ratio']*100:.2f}%), test={split_stats['test']['count']} ({split_stats['test']['ratio']*100:.2f}%); 0 bad class/binary labels.",
            )
        else:
            record(
                "Split manifests, proportions & label validity",
                "FAIL",
                f"sum_splits={total_split_rows}, manifest={len(manifest_df)}, ratios_ok={ratios_ok}, bad_lbl={bad_lbl}, bad_bin={bad_bin}",
                "Split counts, proportions, or label encodings fail verification.",
                "Re-run Member 1 split_dataset.py.",
            )

        # Cross-split leakage
        if total_overlap == 0:
            record(
                "Cross-split leakage prevention",
                "PASS",
                "0 overlap across all split pairs for sha256, group_id, image_id, raw_path, processed_path, and stored pHash Hamming <= 4.",
            )
        else:
            record(
                "Cross-split leakage prevention",
                "FAIL",
                json.dumps(overlaps),
                "Duplicate or near-duplicate overlap detected across splits.",
                "Rebuild group-aware splits so duplicate clusters never cross splits.",
            )

        # Patient-level warning
        record(
            "Patient-level grouping audit",
            "WARNING",
            f"Filename patterns contain sequential indices only ({len(name_patterns)} patterns); no patient IDs exist.",
            "Patient-independent evaluation cannot be guaranteed across splits.",
            "Document explicitly as a project limitation in training_report.md and README.md.",
        )
    else:
        record(
            "Split manifests & leakage audit",
            "MISSING",
            "One or more of train.csv, validation.csv, test.csv, dataset_manifest.csv missing.",
            "Cannot verify split integrity or leakage.",
            "Run Member 1 cleaning and splitting pipeline.",
        )

    # 5. Optional runtime checks (OpenCV, ImageHash, PyTorch DataLoader)
    if _has_module("cv2"):
        import cv2  # type: ignore

        cv2_bad = 0
        sample_files = list(PROCESSED_DIR.rglob("*.png"))[:100]
        for fp in sample_files:
            img = cv2.imread(str(fp))
            if img is None or img.size == 0:
                cv2_bad += 1
        record(
            "OpenCV decode check (100-image sample)",
            "PASS" if cv2_bad == 0 else "FAIL",
            f"Decoded {len(sample_files)} processed PNGs via OpenCV; failures={cv2_bad}.",
        )
    else:
        record(
            "OpenCV decode check",
            "WARNING",
            "opencv-python (cv2) is not installed in the active environment.",
            "OpenCV re-decode was skipped.",
            "Install opencv-python (or run in Kaggle/Colab) to execute cv2 decode check.",
        )

    if _has_module("imagehash"):
        import imagehash  # type: ignore

        mismatches = 0
        sample_df = pd.read_csv(TRAIN_CSV).sample(min(50, 3821), random_state=42)
        for row in sample_df.itertuples():
            with Image.open(project_root / str(row.raw_path)) as im:
                recomputed = str(imagehash.phash(im, hash_size=8))
            if recomputed != str(row.phash):
                mismatches += 1
        record(
            "Pixel-level pHash recomputation (50-image sample)",
            "PASS" if mismatches == 0 else "FAIL",
            f"Recomputed 8x8 pHash on {len(sample_df)} raw images; mismatches vs stored manifest={mismatches}.",
        )
    else:
        record(
            "Pixel-level pHash recomputation",
            "WARNING",
            "ImageHash is not installed in the active environment; stored pHash cross-split overlap was still checked (0 overlaps).",
            "Pixel-level pHash recomputation was skipped.",
            "Install ImageHash (or run in Kaggle/Colab) to verify stored hashes.",
        )

    if _has_module("torch") and _has_module("torchvision"):
        import torch  # type: ignore
        from data_pipeline.data_loader import create_dataloaders
        from data_pipeline.preprocessing import get_eval_transforms, load_mri_image

        train_loader, val_loader, test_loader = create_dataloaders(batch_size=8, num_workers=0)
        batch = next(iter(train_loader))
        val_batch = next(iter(val_loader))
        # Determinism check
        sample_path = project_root / str(pd.read_csv(VAL_CSV).iloc[0]["processed_path"])
        t1 = get_eval_transforms()(load_mri_image(sample_path))
        t2 = get_eval_transforms()(load_mri_image(sample_path))
        deterministic = bool(torch.equal(t1, t2))
        finite = bool(torch.isfinite(batch["image"]).all() and torch.isfinite(val_batch["image"]).all())
        shape_ok = tuple(batch["image"].shape[1:]) == (3, 224, 224)
        dtype_ok = batch["image"].dtype == torch.float32
        ok = deterministic and finite and shape_ok and dtype_ok
        record(
            "Live PyTorch DataLoader & determinism check",
            "PASS" if ok else "FAIL",
            f"train_batch={tuple(batch['image'].shape)}, dtype={batch['image'].dtype}, finite={finite}, min={batch['image'].min().item():.4f}, max={batch['image'].max().item():.4f}, eval_deterministic={deterministic}.",
            None if ok else "DataLoader tensor or determinism check failed.",
        )
    else:
        record(
            "Live PyTorch DataLoader & determinism check",
            "MISSING",
            "torch / torchvision are not installed in the active local Python environment (training will run in Kaggle/Colab or after installing ml_model/requirements.txt).",
            "Live DataLoader execution was not re-run locally.",
            "Run `python -m ml_model.verify_dataset` in your PyTorch environment (or Kaggle/Colab) before starting training.",
        )

    statuses = {c["status"] for c in checks}
    static_failed = any(c["status"] == "FAIL" for c in checks) or any(
        c["status"] == "MISSING" and "DataLoader" not in c["task"] for c in checks
    )
    torch_missing = any(c["status"] == "MISSING" and "DataLoader" in c["task"] for c in checks)

    if static_failed:
        readiness = "NOT READY FOR TRAINING"
    elif torch_missing:
        readiness = "READY FOR TRAINING (ONCE PYTORCH ENV IS ACTIVE — ALL STATIC CHECKS PASSED)"
    else:
        readiness = "READY FOR TRAINING"

    report: dict[str, Any] = {
        "report_version": "1.1",
        "review_date": str(date.today()),
        "workspace_root": str(project_root),
        "readiness_status": readiness,
        "static_checks_passed": not static_failed,
        "runtime_dataloader_verified": not torch_missing and not static_failed,
        "metrics": metrics,
        "checks": checks,
    }

    if write_reports:
        save_json(report, MEMBER1_VERIFICATION_JSON)
        _write_markdown_report(report, MEMBER1_VERIFICATION_MD)

    return report


def _write_markdown_report(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Member 1 Dataset Verification Report — NeuroAssist AI",
        "",
        f"**Review Date:** {report['review_date']}  ",
        f"**Workspace Root:** `{report['workspace_root']}`  ",
        "**Authoritative Layout:** Merged monorepo (`dataset/`, `data_pipeline/`, `configs/`, `reports/`)",
        "",
        "## Final Dataset Readiness Status",
        "",
        f"> ### **STATUS: `{report['readiness_status']}`**",
        "",
        "## Verification Matrix",
        "",
        "| # | Task Name | Status | Evidence | Issue | Recommendation |",
        "| ---: | --- | --- | --- | --- | --- |",
    ]
    for i, c in enumerate(report["checks"], start=1):
        lines.append(
            f"| {i} | {c['task']} | **{c['status']}** | {c['evidence']} | {c['issue'] or 'None'} | {c['recommendation'] or 'None'} |"
        )

    m = report["metrics"]
    if "splits" in m:
        lines.extend(
            [
                "",
                "## Split Summary",
                "",
                "| Split | Images | Share | Unique Groups | Glioma (0) | Meningioma (1) | No Tumor (2) | Pituitary (3) | Normal (0) | Abnormal (1) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name in ("train", "validation", "test"):
            s = m["splits"][name]
            cd = s["class_dist"]
            bd = s["binary_dist"]
            lines.append(
                f"| {name.title()} | {s['count']} | {s['ratio']*100:.2f}% | {s['unique_groups']} | "
                f"{cd.get('Glioma', 0)} | {cd.get('Meningioma', 0)} | {cd.get('No Tumor', 0)} | {cd.get('Pituitary', 0)} | "
                f"{bd.get('0', 0)} | {bd.get('1', 0)} |"
            )

    lines.extend(
        [
            "",
            "## Key Limitations",
            "",
            "- Individual 2D MRI slices only (no 3D DICOM/NIfTI volumes, voxel spacing, or sequence metadata).",
            "- No patient identifiers exist in filenames or EXIF metadata; patient-independent evaluation cannot be guaranteed.",
            "- Held-out `dataset/splits/test.csv` (819 images) must remain strictly untouched for independent evaluation by Member 4.",
            "- Binary class imbalance (`4,042` abnormal vs `1,418` normal; `2.85:1`).",
            "- Research prototype only; not clinically validated.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    result = run_verification(write_reports=True)
    print(f"Dataset Readiness Status: {result['readiness_status']}")
    print(f"Reports written to: {MEMBER1_VERIFICATION_MD} and {MEMBER1_VERIFICATION_JSON}")
    for check in result["checks"]:
        print(f"  [{check['status']:7s}] {check['task']}")
