"""Dataset cleaning, deduplication, near-duplicate grouping, and processed export.

Never modifies or deletes any files in `dataset/raw/`.
Reads from `dataset/raw/`, writes:
  - `dataset/processed/<canonical_class>/<image_id>.png` (224x224 RGB letterboxed)
  - `reports/cleaning_report.csv` (audit row for every raw image)
  - `reports/dataset_manifest.csv` (clean kept images ready for splitting)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from data_pipeline.config import (
    CLEANING_REPORT_CSV,
    DATASET_MANIFEST_CSV,
    PROCESSED_DIR,
    RAW_DIR,
    REPORTS_DIR,
    ensure_project_dirs,
    load_class_mapping,
    load_preprocessing_config,
    to_project_relative,
)
from data_pipeline.extract_dataset import discover_class_folders
from data_pipeline.preprocessing import save_letterboxed_image

CLASS_SHORT_PREFIX = {
    "Glioma": "gl",
    "Meningioma": "me",
    "No Tumor": "no",
    "Pituitary": "pi",
}

# Precomputed 8-bit popcount lookup table for fast Hamming distance computation.
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file's raw bytes."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image_file(file_path: Path, hash_size: int = 8) -> dict[str, Any]:
    """Validate readability with both Pillow and OpenCV and compute perceptual hash."""
    info: dict[str, Any] = {
        "readable": False,
        "error": "",
        "orig_width": None,
        "orig_height": None,
        "orig_mode": "",
        "orig_format": "",
        "orig_channels": None,
        "file_size_bytes": 0,
        "sha256": "",
        "phash_hex": "",
        "phash_bytes": None,
        "has_exif": False,
        "is_constant": False,
    }

    try:
        file_size = file_path.stat().st_size
        info["file_size_bytes"] = file_size
        if file_size == 0:
            info["error"] = "zero_byte_file"
            return info

        info["sha256"] = compute_sha256(file_path)

        # Stage 1: PIL structural verification.
        with Image.open(file_path) as img_verify:
            info["orig_format"] = str(img_verify.format or file_path.suffix.lstrip(".").upper())
            img_verify.verify()

        # Stage 2: Full PIL pixel decode + EXIF check + pHash.
        with Image.open(file_path) as img:
            exif = img.getexif()
            info["has_exif"] = bool(exif and len(exif) > 0)
            img = ImageOps.exif_transpose(img)
            img.load()
            width, height = img.size
            if width <= 0 or height <= 0:
                info["error"] = f"invalid_dimensions:{width}x{height}"
                return info

            info["orig_width"] = int(width)
            info["orig_height"] = int(height)
            info["orig_mode"] = str(img.mode)
            info["orig_channels"] = len(img.getbands())

            gray = img.convert("L")
            gray_arr = np.asarray(gray)
            if gray_arr.size == 0:
                info["error"] = "empty_pixel_array"
                return info
            info["is_constant"] = bool(gray_arr.min() == gray_arr.max())

            ph = imagehash.phash(gray, hash_size=hash_size)
            info["phash_hex"] = str(ph)
            info["phash_bytes"] = np.packbits(ph.hash.astype(np.uint8).ravel())

        # Stage 3: Cross-check with OpenCV decode to ensure downstream compatibility.
        # np.fromfile handles Unicode/space paths safely on Windows.
        raw_bytes = np.fromfile(str(file_path), dtype=np.uint8)
        cv_img = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
        if cv_img is None or cv_img.size == 0:
            info["error"] = "opencv_decode_failed"
            return info

        info["readable"] = True
        return info

    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info


def find_near_duplicate_pairs(
    phash_matrix: np.ndarray,
    max_distance: int,
    block_size: int = 512,
) -> tuple[list[tuple[int, int, int]], dict[int, int]]:
    """Find all pairs (i < j) with Hamming distance <= max_distance.

    Also returns a histogram of pair counts for distances 0..max_distance+4
    to support transparent threshold auditing.
    """
    n = phash_matrix.shape[0]
    pairs: list[tuple[int, int, int]] = []
    hist_max = max_distance + 4
    hist: Counter[int] = Counter()

    if n < 2:
        return pairs, {}

    for start_i in range(0, n, block_size):
        end_i = min(start_i + block_size, n)
        blk_i = phash_matrix[start_i:end_i]  # (Bi, B)

        # Diagonal block
        xor_diag = np.bitwise_xor(blk_i[:, None, :], blk_i[None, :, :])
        dist_diag = _POPCOUNT_LUT[xor_diag].sum(axis=2)
        iu, ju = np.triu_indices(end_i - start_i, k=1)
        d_vals = dist_diag[iu, ju]
        for d in range(hist_max + 1):
            c = int(np.sum(d_vals == d))
            if c:
                hist[d] += c
        hit_idx = np.nonzero(d_vals <= max_distance)[0]
        for k in hit_idx:
            pairs.append((start_i + int(iu[k]), start_i + int(ju[k]), int(d_vals[k])))

        # Off-diagonal blocks
        for start_j in range(end_i, n, block_size):
            end_j = min(start_j + block_size, n)
            blk_j = phash_matrix[start_j:end_j]
            xor_off = np.bitwise_xor(blk_i[:, None, :], blk_j[None, :, :])
            dist_off = _POPCOUNT_LUT[xor_off].sum(axis=2)
            for d in range(hist_max + 1):
                c = int(np.sum(dist_off == d))
                if c:
                    hist[d] += c
            ri, rj = np.nonzero(dist_off <= max_distance)
            for a, b in zip(ri, rj):
                pairs.append((start_i + int(a), start_j + int(b), int(dist_off[a, b])))

    return pairs, {d: hist[d] for d in sorted(hist.keys())}


def clean_dataset(
    hamming_threshold: int | None = None,
    export_processed: bool = True,
) -> dict[str, Any]:
    """Run full cleaning, deduplication, near-duplicate grouping, and processed export."""
    ensure_project_dirs()
    class_mapping = load_class_mapping()
    prep_cfg = load_preprocessing_config()
    clean_cfg = prep_cfg["cleaning"]

    supported_exts = {e.lower() for e in clean_cfg["supported_extensions"]}
    hash_size = int(clean_cfg["perceptual_hash_size"])
    if hamming_threshold is None:
        hamming_threshold = int(clean_cfg["near_duplicate_hamming_threshold"])

    class_to_idx: dict[str, int] = class_mapping["class_to_idx"]
    binary_mapping: dict[str, int] = class_mapping["binary_mapping"]

    discovered = discover_class_folders(RAW_DIR)
    if not discovered:
        raise RuntimeError(f"No valid class folders found in {RAW_DIR}. Run extract_dataset.py first.")

    print(f"[INFO] Scanning raw images in {to_project_relative(RAW_DIR)}...")
    records: list[dict[str, Any]] = []
    phash_list: list[np.ndarray] = []
    readable_indices: list[int] = []

    for folder_path, canonical_class in discovered:
        for file_path in sorted(folder_path.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in supported_exts:
                continue

            info = inspect_image_file(file_path, hash_size=hash_size)
            rec = {
                "raw_path": to_project_relative(file_path),
                "filename": file_path.name,
                "raw_folder": folder_path.name,
                "canonical_class": canonical_class,
                "class_label": int(class_to_idx[canonical_class]),
                "binary_label": int(binary_mapping[canonical_class]),
                "readable": info["readable"],
                "error": info["error"],
                "orig_width": info["orig_width"],
                "orig_height": info["orig_height"],
                "orig_mode": info["orig_mode"],
                "orig_format": info["orig_format"],
                "orig_channels": info["orig_channels"],
                "file_size_bytes": info["file_size_bytes"],
                "sha256": info["sha256"],
                "phash": info["phash_hex"],
                "has_exif": info["has_exif"],
                "is_constant": info["is_constant"],
                "status": "pending",
                "exclusion_reason": "",
                "exact_dup_group_id": "",
                "near_dup_group_id": "",
                "has_label_conflict": False,
                "conflict_classes": "",
                "image_id": "",
                "processed_path": "",
            }
            idx = len(records)
            records.append(rec)
            if info["readable"]:
                readable_indices.append(idx)
                phash_list.append(info["phash_bytes"])
            else:
                rec["status"] = "excluded_corrupted"
                rec["exclusion_reason"] = info["error"]

    total_scanned = len(records)
    corrupted_count = sum(1 for r in records if r["status"] == "excluded_corrupted")
    exif_count = sum(1 for r in records if r["has_exif"])
    constant_count = sum(1 for r in records if r["is_constant"])
    print(f"[INFO] Scanned {total_scanned} images | readable={len(readable_indices)} | corrupted={corrupted_count}")
    print(f"[INFO] EXIF present: {exif_count} | constant-pixel images: {constant_count}")

    # Step 1: Exact duplicate detection via SHA-256.
    sha_groups: dict[str, list[int]] = defaultdict(list)
    for idx in readable_indices:
        sha_groups[records[idx]["sha256"]].append(idx)

    exact_dup_groups_same = 0
    exact_dup_groups_conflict = 0
    exact_dup_extras_removed = 0
    exact_conflict_removed = 0
    after_exact_indices: list[int] = []

    exact_group_counter = 0
    for sha, idx_list in sorted(sha_groups.items()):
        idx_list_sorted = sorted(idx_list, key=lambda i: records[i]["raw_path"])
        classes_in_group = sorted({records[i]["canonical_class"] for i in idx_list_sorted})

        if len(idx_list_sorted) > 1:
            exact_group_counter += 1
            grp_id = f"EX_{exact_group_counter:04d}"
            for i in idx_list_sorted:
                records[i]["exact_dup_group_id"] = grp_id

        if len(classes_in_group) > 1:
            exact_dup_groups_conflict += 1
            conflict_str = "|".join(classes_in_group)
            for i in idx_list_sorted:
                records[i]["status"] = "excluded_conflicting_exact_duplicate"
                records[i]["has_label_conflict"] = True
                records[i]["conflict_classes"] = conflict_str
                records[i]["exclusion_reason"] = f"exact_duplicate_label_conflict:{conflict_str}"
                exact_conflict_removed += 1
        else:
            if len(idx_list_sorted) > 1:
                exact_dup_groups_same += 1
            # Keep deterministic canonical representative.
            keep_idx = idx_list_sorted[0]
            after_exact_indices.append(keep_idx)
            for dup_idx in idx_list_sorted[1:]:
                records[dup_idx]["status"] = "excluded_exact_duplicate"
                records[dup_idx]["exclusion_reason"] = (
                    f"exact_duplicate_of:{records[keep_idx]['raw_path']}"
                )
                exact_dup_extras_removed += 1

    print(
        f"[INFO] Exact SHA-256 duplicates: same_class_groups={exact_dup_groups_same} "
        f"(extras_excluded={exact_dup_extras_removed}) | "
        f"conflicting_label_groups={exact_dup_groups_conflict} "
        f"(images_excluded={exact_conflict_removed})"
    )

    # Step 2: Perceptual hash near-duplicate clustering on surviving unique-byte images.
    idx_to_pos = {idx: pos for pos, idx in enumerate(readable_indices)}
    survivor_phash = np.vstack([phash_list[idx_to_pos[i]] for i in after_exact_indices])
    print(f"[INFO] Computing pairwise pHash Hamming distances for {len(after_exact_indices)} unique images...")
    near_pairs, dist_hist = find_near_duplicate_pairs(survivor_phash, max_distance=hamming_threshold)
    print(f"[INFO] pHash pair distance histogram (0..{hamming_threshold + 4}): {dist_hist}")
    print(f"[INFO] Near-duplicate pairs at Hamming <= {hamming_threshold}: {len(near_pairs)}")

    uf = _UnionFind(len(after_exact_indices))
    same_class_near_pairs = 0
    conflict_near_pairs = 0
    conflicting_near_positions: set[int] = set()

    for pa, pb, _dist in near_pairs:
        uf.union(pa, pb)
        ca = records[after_exact_indices[pa]]["canonical_class"]
        cb = records[after_exact_indices[pb]]["canonical_class"]
        if ca == cb:
            same_class_near_pairs += 1
        else:
            conflict_near_pairs += 1
            conflicting_near_positions.add(pa)
            conflicting_near_positions.add(pb)

    components: dict[int, list[int]] = defaultdict(list)
    for pos in range(len(after_exact_indices)):
        components[uf.find(pos)].append(pos)

    near_dup_groups_same = 0
    near_dup_groups_conflict = 0
    near_conflict_removed = 0
    near_group_sizes: Counter[int] = Counter()

    group_counter = 0
    kept_indices: list[int] = []
    for _root, pos_list in sorted(components.items(), key=lambda kv: min(kv[1])):
        rec_indices = [after_exact_indices[p] for p in pos_list]
        classes_in_comp = sorted({records[i]["canonical_class"] for i in rec_indices})
        group_counter += 1
        grp_id = f"NG_{group_counter:05d}"

        for i in rec_indices:
            records[i]["near_dup_group_id"] = grp_id

        if len(classes_in_comp) > 1:
            near_dup_groups_conflict += 1
            conflict_str = "|".join(classes_in_comp)
            for p in pos_list:
                i = after_exact_indices[p]
                records[i]["has_label_conflict"] = True
                records[i]["conflict_classes"] = conflict_str
                if p in conflicting_near_positions:
                    records[i]["status"] = "excluded_conflicting_near_duplicate"
                    records[i]["exclusion_reason"] = (
                        f"near_duplicate_label_conflict_hamming<={hamming_threshold}:{conflict_str}"
                    )
                    near_conflict_removed += 1
                else:
                    # Connected only transitively; also exclude whole conflicting component for safety.
                    records[i]["status"] = "excluded_conflicting_near_duplicate"
                    records[i]["exclusion_reason"] = (
                        f"near_duplicate_conflict_component:{conflict_str}"
                    )
                    near_conflict_removed += 1
        else:
            if len(rec_indices) > 1:
                near_dup_groups_same += 1
            near_group_sizes[len(rec_indices)] += 1
            for i in rec_indices:
                records[i]["status"] = "kept"
                kept_indices.append(i)

    print(
        f"[INFO] Near-duplicate clustering (pHash Hamming <= {hamming_threshold}): "
        f"same_class_pairs={same_class_near_pairs} (groups>1={near_dup_groups_same}) | "
        f"conflict_pairs={conflict_near_pairs} (conflict_groups={near_dup_groups_conflict}, "
        f"images_excluded={near_conflict_removed})"
    )

    # Also tag near_dup_group_id on excluded exact duplicates for full audit traceability.
    sha_to_near_group: dict[str, str] = {}
    for i in after_exact_indices:
        sha_to_near_group[records[i]["sha256"]] = records[i]["near_dup_group_id"]
    for rec in records:
        if rec["status"] == "excluded_exact_duplicate" and rec["sha256"] in sha_to_near_group:
            rec["near_dup_group_id"] = sha_to_near_group[rec["sha256"]]

    # Assign deterministic image IDs and export letterboxed 224x224 PNGs to dataset/processed/.
    kept_indices_sorted = sorted(
        kept_indices,
        key=lambda i: (records[i]["canonical_class"], records[i]["raw_path"]),
    )
    class_counters: Counter[str] = Counter()

    if export_processed:
        print(f"[INFO] Exporting {len(kept_indices_sorted)} cleaned 224x224 RGB PNGs to {to_project_relative(PROCESSED_DIR)}...")
        for cls_name in class_to_idx:
            (PROCESSED_DIR / cls_name).mkdir(parents=True, exist_ok=True)

    # Compute kept group sizes for manifest convenience.
    kept_group_counts = Counter(records[i]["near_dup_group_id"] for i in kept_indices_sorted)

    manifest_rows: list[dict[str, Any]] = []
    for i in kept_indices_sorted:
        rec = records[i]
        cls_name = rec["canonical_class"]
        class_counters[cls_name] += 1
        prefix = CLASS_SHORT_PREFIX[cls_name]
        image_id = f"{prefix}_{class_counters[cls_name]:05d}"
        rec["image_id"] = image_id

        proc_rel = ""
        if export_processed:
            src_path = RAW_DIR.parent.parent / rec["raw_path"]
            dst_path = PROCESSED_DIR / cls_name / f"{image_id}.png"
            if not dst_path.exists():
                save_letterboxed_image(src_path, dst_path)
            proc_rel = to_project_relative(dst_path)
            rec["processed_path"] = proc_rel

        manifest_rows.append(
            {
                "image_id": image_id,
                "raw_path": rec["raw_path"],
                "processed_path": proc_rel,
                "canonical_class": cls_name,
                "class_label": rec["class_label"],
                "binary_label": rec["binary_label"],
                "sha256": rec["sha256"],
                "phash": rec["phash"],
                "near_dup_group_id": rec["near_dup_group_id"],
                "near_dup_group_size": kept_group_counts[rec["near_dup_group_id"]],
                "orig_width": rec["orig_width"],
                "orig_height": rec["orig_height"],
                "orig_mode": rec["orig_mode"],
                "orig_format": rec["orig_format"],
                "orig_channels": rec["orig_channels"],
                "file_size_bytes": rec["file_size_bytes"],
                "is_constant": rec["is_constant"],
            }
        )

    # Save cleaning report CSV and clean manifest CSV.
    cleaning_df = pd.DataFrame(records)
    cleaning_df.to_csv(CLEANING_REPORT_CSV, index=False, encoding="utf-8")

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(DATASET_MANIFEST_CSV, index=False, encoding="utf-8")

    status_counts = dict(Counter(r["status"] for r in records))
    kept_class_counts = dict(sorted(Counter(m["canonical_class"] for m in manifest_rows).items()))
    kept_binary_counts = dict(sorted(Counter(str(m["binary_label"]) for m in manifest_rows).items()))

    summary = {
        "total_raw_scanned": total_scanned,
        "status_counts": status_counts,
        "corrupted_excluded": corrupted_count,
        "exif_present_count": exif_count,
        "constant_pixel_count": constant_count,
        "exact_duplicate_same_class_groups": exact_dup_groups_same,
        "exact_duplicate_extras_excluded": exact_dup_extras_removed,
        "exact_duplicate_conflict_groups": exact_dup_groups_conflict,
        "exact_duplicate_conflict_images_excluded": exact_conflict_removed,
        "phash_hamming_threshold": hamming_threshold,
        "phash_pair_distance_histogram": dist_hist,
        "near_duplicate_same_class_pairs": same_class_near_pairs,
        "near_duplicate_same_class_groups_gt1": near_dup_groups_same,
        "near_duplicate_conflict_pairs": conflict_near_pairs,
        "near_duplicate_conflict_groups": near_dup_groups_conflict,
        "near_duplicate_conflict_images_excluded": near_conflict_removed,
        "total_kept_images": len(manifest_rows),
        "kept_unique_near_dup_groups": len(kept_group_counts),
        "kept_class_counts": kept_class_counts,
        "kept_binary_counts": kept_binary_counts,
        "largest_near_dup_group_size": max(kept_group_counts.values()) if kept_group_counts else 0,
    }

    cleaning_summary_path = REPORTS_DIR / "cleaning_summary.json"
    with cleaning_summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("\n=== Cleaning Summary ===")
    print(f"  Raw images scanned             : {total_scanned}")
    print(f"  Corrupted excluded             : {corrupted_count}")
    print(f"  Exact dup extras excluded      : {exact_dup_extras_removed}")
    print(f"  Exact conflict excluded        : {exact_conflict_removed}")
    print(f"  Near-dup conflict excluded     : {near_conflict_removed}")
    print(f"  Clean images kept              : {len(manifest_rows)}")
    print(f"  Kept near-duplicate groups     : {len(kept_group_counts)} (max size={summary['largest_near_dup_group_size']})")
    print(f"  Kept per-class counts          : {kept_class_counts}")
    print(f"  Saved cleaning report          : {to_project_relative(CLEANING_REPORT_CSV)}")
    print(f"  Saved clean dataset manifest   : {to_project_relative(DATASET_MANIFEST_CSV)}")

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean and deduplicate raw Brain MRI dataset.")
    parser.add_argument(
        "--hamming-threshold",
        type=int,
        default=None,
        help="Override pHash Hamming threshold for near-duplicate grouping.",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Skip writing 224x224 letterboxed PNGs into dataset/processed/.",
    )
    args = parser.parse_args()

    try:
        clean_dataset(
            hamming_threshold=args.hamming_threshold,
            export_processed=not args.no_export,
        )
    except Exception as exc:
        print(f"[ERROR] Dataset cleaning failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
