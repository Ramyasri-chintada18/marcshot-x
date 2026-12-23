"""Comprehensive validation suite for the prepared NeuroAssist AI dataset pipeline.

Verifies:
- Split manifest sizes and completeness
- Zero corrupted/unreadable images in raw & processed paths
- Zero exact-duplicate (SHA-256) and near-duplicate leakage across splits
- Label integrity (4-class encoding + binary flagging consistency)
- Consistent processed image dimensions (224x224) and channels (RGB)
- PyTorch DataLoader execution, tensor shapes, finite values, and normalization
- Raw vs processed evaluation transform consistency
- Saves a sample batch visualization to `reports/sample_batch_preview.png`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from data_pipeline.clean_dataset import _POPCOUNT_LUT
from data_pipeline.config import (
    DATASET_MANIFEST_CSV,
    PROJECT_ROOT,
    SAMPLE_BATCH_PNG,
    TEST_CSV,
    TRAIN_CSV,
    VAL_CSV,
    VALIDATION_SUMMARY_JSON,
    ensure_project_dirs,
    load_class_mapping,
    load_preprocessing_config,
    to_project_relative,
)
from data_pipeline.data_loader import create_dataloaders
from data_pipeline.preprocessing import (
    denormalize_tensor,
    get_eval_transforms,
    load_mri_image,
)


def _phash_hex_to_bytes(hex_str: str) -> np.ndarray:
    return np.frombuffer(bytes.fromhex(hex_str), dtype=np.uint8)


def _cross_split_phash_leaks(df_a: pd.DataFrame, df_b: pd.DataFrame, threshold: int) -> int:
    """Count cross-split image pairs whose pHash Hamming distance <= threshold."""
    if df_a.empty or df_b.empty:
        return 0
    mat_a = np.vstack([_phash_hex_to_bytes(h) for h in df_a["phash"].astype(str)])
    mat_b = np.vstack([_phash_hex_to_bytes(h) for h in df_b["phash"].astype(str)])
    leaks = 0
    block = 256
    for i in range(0, len(mat_a), block):
        blk_a = mat_a[i : i + block]
        for j in range(0, len(mat_b), block):
            blk_b = mat_b[j : j + block]
            xor = np.bitwise_xor(blk_a[:, None, :], blk_b[None, :, :])
            dists = _POPCOUNT_LUT[xor].sum(axis=2)
            leaks += int(np.sum(dists <= threshold))
    return leaks


def _save_sample_batch_grid(
    batch: dict[str, Any],
    idx_to_class: dict[str, str],
    output_path: Path,
    max_items: int = 16,
) -> None:
    images = batch["image"]
    labels = batch["label"]
    binary_labels = batch["binary_label"]
    image_ids = batch["image_id"]

    count = min(max_items, len(images))
    cols = 4
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes_flat = np.array(axes).reshape(-1)

    for idx in range(len(axes_flat)):
        ax = axes_flat[idx]
        if idx >= count:
            ax.axis("off")
            continue
        img_np = denormalize_tensor(images[idx])
        cls_id = int(labels[idx].item())
        bin_id = int(binary_labels[idx].item())
        cls_name = idx_to_class[str(cls_id)]
        flag_str = "Abnormal(1)" if bin_id == 1 else "Normal(0)"
        ax.imshow(img_np)
        ax.set_title(f"{cls_name} ({cls_id})\n{flag_str} | {image_ids[idx]}", fontsize=8)
        ax.axis("off")

    fig.suptitle("NeuroAssist AI — Sample Training Batch Preview (Denormalized)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def validate_pipeline() -> dict[str, Any]:
    """Run all dataset, split, image, and DataLoader validation checks."""
    ensure_project_dirs()
    class_mapping = load_class_mapping()
    prep_cfg = load_preprocessing_config()
    target_h, target_w = map(int, prep_cfg["image_size"])
    expected_channels = int(prep_cfg["input_channels"])
    phash_threshold = int(prep_cfg["cleaning"]["near_duplicate_hamming_threshold"])
    idx_to_class: dict[str, str] = class_mapping["idx_to_class"]
    class_to_idx: dict[str, int] = class_mapping["class_to_idx"]
    binary_map: dict[str, int] = class_mapping["binary_mapping"]

    manifest_df = pd.read_csv(DATASET_MANIFEST_CSV)
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)

    checks: dict[str, dict[str, Any]] = {}

    # 1. Split sizes check
    total_split = len(train_df) + len(val_df) + len(test_df)
    checks["split_sizes_match_manifest"] = {
        "passed": total_split == len(manifest_df) and len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0,
        "manifest_count": int(len(manifest_df)),
        "train_count": int(len(train_df)),
        "validation_count": int(len(val_df)),
        "test_count": int(len(test_df)),
        "ratios": {
            "train": round(len(train_df) / total_split, 4),
            "validation": round(len(val_df) / total_split, 4),
            "test": round(len(test_df) / total_split, 4),
        },
    }

    # 2. Exact & group leakage check across splits
    split_frames = {"train": train_df, "validation": val_df, "test": test_df}
    exact_overlap = 0
    group_overlap = 0
    id_overlap = 0
    near_dup_cross_pairs = 0
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        exact_overlap += len(set(split_frames[a]["sha256"]) & set(split_frames[b]["sha256"]))
        group_overlap += len(
            set(split_frames[a]["near_dup_group_id"]) & set(split_frames[b]["near_dup_group_id"])
        )
        id_overlap += len(set(split_frames[a]["image_id"]) & set(split_frames[b]["image_id"]))
        near_dup_cross_pairs += _cross_split_phash_leaks(split_frames[a], split_frames[b], phash_threshold)

    checks["no_cross_split_leakage"] = {
        "passed": (exact_overlap == 0 and group_overlap == 0 and id_overlap == 0 and near_dup_cross_pairs == 0),
        "exact_sha256_overlap": exact_overlap,
        "near_dup_group_overlap": group_overlap,
        "image_id_overlap": id_overlap,
        "cross_split_phash_pairs_le_threshold": near_dup_cross_pairs,
        "phash_threshold_checked": phash_threshold,
    }

    # 3. Label encoding integrity
    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
    bad_class_labels = 0
    bad_binary_labels = 0
    for _, row in combined.iterrows():
        cls_name = str(row["canonical_class"])
        cls_lbl = int(row["class_label"])
        bin_lbl = int(row["binary_label"])
        if cls_name not in class_to_idx or class_to_idx[cls_name] != cls_lbl:
            bad_class_labels += 1
        if cls_name not in binary_map or binary_map[cls_name] != bin_lbl:
            bad_binary_labels += 1

    checks["label_encoding_valid"] = {
        "passed": bad_class_labels == 0 and bad_binary_labels == 0,
        "bad_class_labels": bad_class_labels,
        "bad_binary_labels": bad_binary_labels,
        "unique_class_labels": sorted(int(x) for x in combined["class_label"].unique()),
        "unique_binary_labels": sorted(int(x) for x in combined["binary_label"].unique()),
    }

    # 4. Verify all prepared images exist, are readable, and have exact shape (224, 224, RGB)
    corrupted_raw = 0
    corrupted_processed = 0
    wrong_size_processed = 0
    wrong_mode_processed = 0
    has_processed = "processed_path" in combined.columns and combined["processed_path"].notna().all()

    for _, row in combined.iterrows():
        raw_p = PROJECT_ROOT / str(row["raw_path"])
        try:
            with Image.open(raw_p) as im:
                im.load()
        except Exception:
            corrupted_raw += 1

        if has_processed:
            proc_p = PROJECT_ROOT / str(row["processed_path"])
            try:
                with Image.open(proc_p) as pim:
                    pim.load()
                    if pim.size != (target_w, target_h):
                        wrong_size_processed += 1
                    if pim.mode != "RGB":
                        wrong_mode_processed += 1
            except Exception:
                corrupted_processed += 1

    checks["images_readable_and_consistent"] = {
        "passed": (
            corrupted_raw == 0
            and corrupted_processed == 0
            and wrong_size_processed == 0
            and wrong_mode_processed == 0
            and bool(has_processed)
        ),
        "processed_files_present": bool(has_processed),
        "corrupted_raw_count": corrupted_raw,
        "corrupted_processed_count": corrupted_processed,
        "wrong_size_processed_count": wrong_size_processed,
        "wrong_mode_processed_count": wrong_mode_processed,
        "expected_size": [target_h, target_w],
        "expected_mode": "RGB",
    }

    # 5. Consistency check: eval transforms on raw vs processed PNG
    eval_tf = get_eval_transforms()
    sample_rows = combined.iloc[:: max(1, len(combined) // 20)].head(20)
    max_abs_diff = 0.0
    for _, row in sample_rows.iterrows():
        t_raw = eval_tf(load_mri_image(PROJECT_ROOT / str(row["raw_path"])))
        t_proc = eval_tf(load_mri_image(PROJECT_ROOT / str(row["processed_path"])))
        diff = float((t_raw - t_proc).abs().max().item())
        if diff > max_abs_diff:
            max_abs_diff = diff

    checks["raw_vs_processed_eval_consistency"] = {
        "passed": max_abs_diff < 1e-5,
        "max_abs_tensor_diff_on_sample": round(max_abs_diff, 8),
        "samples_checked": int(len(sample_rows)),
    }

    # 6. DataLoader execution and tensor/normalization checks
    train_dl, val_dl, test_dl = create_dataloaders()
    expected_bs = int(prep_cfg["dataloader"]["default_batch_size"])

    train_batch = next(iter(train_dl))
    val_batch = next(iter(val_dl))
    test_batch = next(iter(test_dl))

    def _batch_stats(batch: dict[str, Any]) -> dict[str, Any]:
        imgs: torch.Tensor = batch["image"]
        return {
            "shape": list(imgs.shape),
            "dtype": str(imgs.dtype),
            "finite": bool(torch.isfinite(imgs).all().item()),
            "min": round(float(imgs.min().item()), 4),
            "max": round(float(imgs.max().item()), 4),
            "channel_means": [round(float(x), 4) for x in imgs.mean(dim=(0, 2, 3)).tolist()],
            "channel_stds": [round(float(x), 4) for x in imgs.std(dim=(0, 2, 3)).tolist()],
            "label_dtype": str(batch["label"].dtype),
            "binary_label_dtype": str(batch["binary_label"].dtype),
            "sample_ids": list(batch["image_id"][:4]),
        }

    train_stats = _batch_stats(train_batch)
    val_stats = _batch_stats(val_batch)
    test_stats = _batch_stats(test_batch)

    shape_ok = (
        tuple(train_batch["image"].shape) == (min(expected_bs, len(train_df)), expected_channels, target_h, target_w)
        and tuple(val_batch["image"].shape) == (min(expected_bs, len(val_df)), expected_channels, target_h, target_w)
        and tuple(test_batch["image"].shape) == (min(expected_bs, len(test_df)), expected_channels, target_h, target_w)
    )
    finite_ok = train_stats["finite"] and val_stats["finite"] and test_stats["finite"]
    norm_cfg = prep_cfg["normalization"]
    # Normalized ImageNet tensor values for uint8 [0, 255] must fall within [(0-max_m)/min_s, (1-min_m)/min_s] ~ [-2.2, 2.7]
    val_min_bound = min((0.0 - m) / s for m, s in zip(norm_cfg["mean"], norm_cfg["std"])) - 0.01
    val_max_bound = max((1.0 - m) / s for m, s in zip(norm_cfg["mean"], norm_cfg["std"])) + 0.01
    norm_range_ok = (
        train_stats["min"] >= val_min_bound
        and train_stats["max"] <= val_max_bound
        and val_stats["min"] >= val_min_bound
        and val_stats["max"] <= val_max_bound
    )

    checks["dataloader_execution_and_tensors"] = {
        "passed": shape_ok and finite_ok and norm_range_ok,
        "batch_size_default": expected_bs,
        "train_num_batches": len(train_dl),
        "val_num_batches": len(val_dl),
        "test_num_batches": len(test_dl),
        "train_batch": train_stats,
        "validation_batch": val_stats,
        "test_batch": test_stats,
        "expected_normalized_bounds": [round(val_min_bound, 4), round(val_max_bound, 4)],
    }

    # Verify deterministic eval transforms (calling twice produces identical tensor)
    t1 = val_dl.dataset[0]["image"]
    t2 = val_dl.dataset[0]["image"]
    eval_deterministic = bool(torch.equal(t1, t2))
    checks["eval_transforms_deterministic"] = {
        "passed": eval_deterministic,
        "note": "Validation/test transforms produce byte-identical tensors across repeated calls.",
    }

    _save_sample_batch_grid(train_batch, idx_to_class, SAMPLE_BATCH_PNG, max_items=16)

    # Overall pass status
    all_passed = all(c["passed"] for c in checks.values())
    result = {
        "all_checks_passed": all_passed,
        "checks": checks,
        "sample_batch_preview": to_project_relative(SAMPLE_BATCH_PNG),
    }

    with VALIDATION_SUMMARY_JSON.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    print("\n=== Dataset Validation Results ===")
    for name, info in checks.items():
        status = "PASS" if info["passed"] else "FAIL"
        print(f"  [{status}] {name}")
    print(f"\nOverall validation status: {'PASS' if all_passed else 'FAIL'}")
    print(f"Sample training batch shape : {train_stats['shape']} | dtype={train_stats['dtype']}")
    print(f"Sample batch value range    : [{train_stats['min']}, {train_stats['max']}]")
    print(f"Sample batch channel means  : {train_stats['channel_means']}")
    print(f"Sample batch channel stds   : {train_stats['channel_stds']}")
    print(f"Sample labels (first 8)     : {train_batch['label'][:8].tolist()}")
    print(f"Sample binary (first 8)     : {train_batch['binary_label'][:8].tolist()}")
    print(f"Sample image_ids (first 4)  : {train_stats['sample_ids']}")
    print(f"Saved batch preview         : {to_project_relative(SAMPLE_BATCH_PNG)}")
    print(f"Saved validation summary    : {to_project_relative(VALIDATION_SUMMARY_JSON)}")

    return result


def main() -> int:
    try:
        result = validate_pipeline()
    except Exception as exc:
        print(f"[ERROR] Dataset validation failed: {exc}", file=sys.stderr)
        return 1
    return 0 if result["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
