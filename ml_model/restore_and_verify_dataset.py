"""Restore recovered organizer-provided MRI dataset into dataset/processed/ and verify splits."""

from __future__ import annotations

import csv
import shutil
from collections import Counter
from pathlib import Path

SRC_ROOT = Path(r"C:\Users\Akshaya\OneDrive\Desktop\MarsShot\Mars-Shot-X-Dataset-")
MANIFEST = SRC_ROOT / "reports" / "split_manifest.csv"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DST = PROJECT_ROOT / "dataset" / "processed"
SPLITS_DST = PROJECT_ROOT / "dataset" / "splits"

CLS_MAP = {
    "glioma": ("Glioma", 0, 1),
    "meningioma": ("Meningioma", 1, 1),
    "notumor": ("No Tumor", 2, 0),
    "pituitary": ("Pituitary", 3, 1),
}

FIELDS = [
    "image_id",
    "raw_path",
    "processed_path",
    "canonical_class",
    "class_label",
    "binary_label",
    "sha256",
    "phash",
    "near_dup_group_id",
    "near_dup_group_size",
    "orig_width",
    "orig_height",
    "orig_mode",
    "orig_format",
    "orig_channels",
    "file_size_bytes",
    "is_constant",
    "split",
]


def main() -> int:
    if not MANIFEST.is_file():
        print(f"ERROR: Manifest not found: {MANIFEST}")
        return 1

    SPLITS_DST.mkdir(parents=True, exist_ok=True)
    for name in ("train.csv", "validation.csv", "test.csv"):
        orig = SPLITS_DST / name
        bak = SPLITS_DST / name.replace(".csv", ".orig.csv")
        if orig.is_file() and not bak.is_file():
            shutil.copy2(orig, bak)

    rows_by_split: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    sha_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    pix_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    grp_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    copied = 0
    missing = 0

    with MANIFEST.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            split = r["split"].strip().lower()
            if split == "val":
                split = "validation"
            lbl_raw = r["class_label"].strip().lower()
            canon, cid, blbl = CLS_MAP[lbl_raw]
            src_rel = r["preprocessed_path"].replace("\\", "/")
            src_img = SRC_ROOT / src_rel
            if not src_img.is_file():
                missing += 1
                continue
            dst_dir = PROC_DST / canon
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_img = dst_dir / src_img.name
            if not dst_img.is_file():
                shutil.copy2(src_img, dst_img)
                copied += 1
            rel_proc = dst_img.relative_to(PROJECT_ROOT).as_posix()
            rel_raw = f"dataset/raw/{r['relative_source_path']}"
            img_id = f"{lbl_raw[:2]}_{src_img.stem}".replace("-", "_")
            rows_by_split[split].append(
                {
                    "image_id": img_id,
                    "raw_path": rel_raw,
                    "processed_path": rel_proc,
                    "canonical_class": canon,
                    "class_label": cid,
                    "binary_label": blbl,
                    "sha256": r["sha256_file"],
                    "phash": r["dhash_hex"],
                    "near_dup_group_id": r["leakage_group_id"],
                    "near_dup_group_size": 1,
                    "orig_width": r["orig_width"],
                    "orig_height": r["orig_height"],
                    "orig_mode": "L",
                    "orig_format": "PNG",
                    "orig_channels": 1,
                    "file_size_bytes": dst_img.stat().st_size,
                    "is_constant": False,
                    "split": split,
                }
            )
            sha_by_split[split].add(r["sha256_file"])
            pix_by_split[split].add(r["sha256_pixel"])
            grp_by_split[split].add(r["leakage_group_id"])

    for split, rows in rows_by_split.items():
        out = SPLITS_DST / f"{split}.csv"
        with out.open("w", newline="", encoding="utf-8") as wf:
            w = csv.DictWriter(wf, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        counts = Counter(x["canonical_class"] for x in rows)
        print(f"SPLIT {split}: total={len(rows)} classes={dict(sorted(counts.items()))}")

    print(f"COPIED={copied} MISSING={missing}")
    total_overlap = 0
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        s_ov = len(sha_by_split[a] & sha_by_split[b])
        p_ov = len(pix_by_split[a] & pix_by_split[b])
        g_ov = len(grp_by_split[a] & grp_by_split[b])
        total_overlap += s_ov + p_ov + g_ov
        print(f"OVERLAP {a}&{b}: sha={s_ov} pixel={p_ov} group={g_ov}")
    return 0 if missing == 0 and total_overlap == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
