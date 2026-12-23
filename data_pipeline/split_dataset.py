"""Duplicate-group-aware stratified 70/15/15 train/validation/test splitting.

Uses patient-level grouping if a `patient_id` column is present and populated;
otherwise groups by `near_dup_group_id` and explicitly documents that
patient-level independence cannot be guaranteed.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from data_pipeline.config import (
    DATASET_MANIFEST_CSV,
    DATASET_STATS_JSON,
    REPORTS_DIR,
    TEST_CSV,
    TRAIN_CSV,
    VAL_CSV,
    ensure_project_dirs,
    load_class_mapping,
    load_preprocessing_config,
    to_project_relative,
)

SPLIT_ORDER = ("train", "validation", "test")


def _assign_groups_stratified(
    df: pd.DataFrame,
    group_col: str,
    ratios: dict[str, float],
    seed: int,
) -> pd.Series:
    """Assign each group to train/validation/test preserving per-class ratios.

    Every group stays wholly inside a single split (zero group leakage).
    Within each class, groups are shuffled deterministically with `seed` and
    placed into the split with the largest remaining quota deficit, breaking
    ties deterministically after placing larger groups first.
    """
    rng = random.Random(seed)
    total_ratio = sum(ratios[s] for s in SPLIT_ORDER)
    norm_ratios = {s: ratios[s] / total_ratio for s in SPLIT_ORDER}

    group_to_split: dict[str, str] = {}

    for cls_name in sorted(df["canonical_class"].unique()):
        cls_df = df[df["canonical_class"] == cls_name]
        grp_counts = cls_df.groupby(group_col).size()
        groups = [(str(gid), int(cnt)) for gid, cnt in grp_counts.items()]

        # Deterministic shuffle, then stable sort descending by size so large
        # clusters are assigned first without skewing small validation/test splits.
        rng.shuffle(groups)
        groups.sort(key=lambda item: item[1], reverse=True)

        cls_total = int(len(cls_df))
        targets = {s: cls_total * norm_ratios[s] for s in SPLIT_ORDER}
        assigned = {s: 0 for s in SPLIT_ORDER}

        for gid, cnt in groups:
            # Prefer split with highest remaining quota relative to target.
            best_split = max(
                SPLIT_ORDER,
                key=lambda s: (targets[s] - assigned[s], -assigned[s]),
            )
            group_to_split[gid] = best_split
            assigned[best_split] += cnt

    return df[group_col].astype(str).map(group_to_split)


def _verify_no_leakage(df: pd.DataFrame, group_col: str) -> None:
    """Assert zero overlap of image_id, sha256, and group IDs across splits."""
    sets_by_split = {
        s: df[df["split"] == s] for s in SPLIT_ORDER
    }
    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    for a, b in pairs:
        for col in ("image_id", "sha256", group_col):
            overlap = set(sets_by_split[a][col].astype(str)) & set(sets_by_split[b][col].astype(str))
            if overlap:
                raise AssertionError(
                    f"Data leakage detected between '{a}' and '{b}' on column '{col}': "
                    f"{len(overlap)} overlapping entries."
                )


def split_dataset(
    manifest_csv: Path = DATASET_MANIFEST_CSV,
    seed: int | None = None,
) -> dict[str, Any]:
    """Create stratified, leakage-free train/validation/test CSV manifests."""
    ensure_project_dirs()
    prep_cfg = load_preprocessing_config()
    class_mapping = load_class_mapping()
    split_cfg = prep_cfg["splitting"]

    if seed is None:
        seed = int(split_cfg["random_seed"])
    ratios: dict[str, float] = {k: float(v) for k, v in split_cfg["ratios"].items()}

    if not manifest_csv.is_file():
        raise FileNotFoundError(f"Clean manifest not found: {manifest_csv}. Run clean_dataset.py first.")

    df = pd.read_csv(manifest_csv)
    if df.empty:
        raise ValueError("Clean dataset manifest is empty.")

    # Check if patient IDs exist and are populated.
    has_patient_ids = (
        "patient_id" in df.columns
        and df["patient_id"].notna().all()
        and (df["patient_id"].astype(str).str.strip() != "").all()
    )
    if has_patient_ids:
        group_col = "patient_id"
        grouping_mode = "patient_level"
        patient_independence_note = "Patient-level IDs found and used for splitting."
    else:
        group_col = "near_dup_group_id"
        grouping_mode = "near_duplicate_group_aware"
        patient_independence_note = (
            "No patient identifiers are present in filenames or EXIF metadata. "
            "Splitting uses SHA-256 deduplication and pHash near-duplicate group-aware "
            "stratified assignment; patient-level independence across splits cannot be guaranteed."
        )

    # Confirm each group belongs strictly to one canonical class.
    multi_class_groups = df.groupby(group_col)["canonical_class"].nunique()
    if (multi_class_groups > 1).any():
        bad = int((multi_class_groups > 1).sum())
        raise ValueError(f"Found {bad} groups spanning multiple classes in {manifest_csv}.")

    df["split"] = _assign_groups_stratified(df, group_col=group_col, ratios=ratios, seed=seed)
    _verify_no_leakage(df, group_col=group_col)

    split_paths = {
        "train": TRAIN_CSV,
        "validation": VAL_CSV,
        "test": TEST_CSV,
    }
    split_summary: dict[str, Any] = {}
    total_n = len(df)

    for split_name in SPLIT_ORDER:
        sub = df[df["split"] == split_name].sort_values(["canonical_class", "image_id"]).reset_index(drop=True)
        out_path = split_paths[split_name]
        sub.to_csv(out_path, index=False, encoding="utf-8")

        cls_counts = {
            cls_name: int((sub["canonical_class"] == cls_name).sum())
            for cls_name in class_mapping["class_to_idx"].keys()
        }
        binary_counts = {
            "0_no_tumor": int((sub["binary_label"] == 0).sum()),
            "1_tumor_abnormal": int((sub["binary_label"] == 1).sum()),
        }
        split_summary[split_name] = {
            "manifest": to_project_relative(out_path),
            "count": int(len(sub)),
            "ratio_actual": round(len(sub) / total_n, 4),
            "ratio_target": ratios[split_name],
            "unique_groups": int(sub[group_col].nunique()),
            "class_counts": cls_counts,
            "binary_counts": binary_counts,
        }

    # Combine with cleaning and EDA summaries if available to build dataset_statistics.json.
    cleaning_summary_path = REPORTS_DIR / "cleaning_summary.json"
    eda_summary_path = REPORTS_DIR / "eda_summary.json"
    stats: dict[str, Any] = {
        "random_seed": seed,
        "grouping_column": group_col,
        "grouping_mode": grouping_mode,
        "patient_level_independence_guaranteed": has_patient_ids,
        "patient_independence_note": patient_independence_note,
        "total_cleaned_images": int(total_n),
        "class_mapping": class_mapping["class_to_idx"],
        "binary_mapping": class_mapping["binary_mapping"],
        "splits": split_summary,
        "leakage_checks": {
            "cross_split_image_id_overlap": 0,
            "cross_split_sha256_overlap": 0,
            "cross_split_group_id_overlap": 0,
        },
    }
    if cleaning_summary_path.is_file():
        with cleaning_summary_path.open("r", encoding="utf-8") as handle:
            stats["cleaning"] = json.load(handle)
    if eda_summary_path.is_file():
        with eda_summary_path.open("r", encoding="utf-8") as handle:
            stats["eda"] = json.load(handle)

    with DATASET_STATS_JSON.open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)

    print("\n=== Dataset Split Summary ===")
    print(f"  Strategy : {grouping_mode} (group_col={group_col}, seed={seed})")
    print(f"  Note     : {patient_independence_note}")
    for split_name in SPLIT_ORDER:
        info = split_summary[split_name]
        print(
            f"  {split_name:<10}: {info['count']:4d} ({info['ratio_actual']*100:5.2f}%) "
            f"| groups={info['unique_groups']:4d} | classes={info['class_counts']}"
        )
    print(f"  Saved statistics JSON: {to_project_relative(DATASET_STATS_JSON)}")

    return stats


def main() -> int:
    try:
        split_dataset()
    except Exception as exc:
        print(f"[ERROR] Dataset splitting failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
