"""Safe dataset extraction and raw directory discovery for NeuroAssist AI.

Supports:
1. Safely extracting `Mars-Shot-X-Dataset--main.zip` (with Zip Slip protection)
   into `dataset/raw/`.
2. Copying an already-extracted organizer folder (such as `../Training/`) into
   `dataset/raw/` without modifying, moving, or deleting any original files.
3. Automatically discovering class folders and printing the folder tree.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

from data_pipeline.config import (
    DEFAULT_ZIP_NAME,
    PROJECT_ROOT,
    RAW_DIR,
    ensure_project_dirs,
    load_class_mapping,
    load_preprocessing_config,
    normalize_class_name,
    to_project_relative,
)


def find_zip_file(explicit_path: Path | None = None) -> Path | None:
    """Locate the organizer-provided dataset ZIP archive."""
    if explicit_path is not None:
        resolved = explicit_path.expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Specified ZIP file not found: {resolved}")
        return resolved

    search_dirs = [
        PROJECT_ROOT,
        PROJECT_ROOT.parent,
        PROJECT_ROOT.parent.parent,
    ]
    for directory in search_dirs:
        candidate = directory / DEFAULT_ZIP_NAME
        if candidate.is_file():
            return candidate

    for directory in search_dirs[:2]:
        zips = sorted(directory.glob("*.zip"))
        if zips:
            return zips[0]

    return None


def safe_extract_zip(zip_path: Path, destination: Path) -> int:
    """Safely extract a ZIP archive while preventing path traversal (Zip Slip)."""
    destination.mkdir(parents=True, exist_ok=True)
    dest_resolved = destination.resolve()
    extracted_count = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise zipfile.BadZipFile(f"Corrupted member detected in archive: {bad_member}")

        for member in zf.infolist():
            member_path = (dest_resolved / member.filename).resolve()
            if not member_path.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe path in ZIP archive blocked: {member.filename}")

            if member.is_dir():
                member_path.mkdir(parents=True, exist_ok=True)
                continue

            member_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, member_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted_count += 1

    return extracted_count


def find_extracted_source_dir() -> Path | None:
    """Look for an already-extracted organizer folder containing class subfolders."""
    mapping = load_class_mapping()
    candidates = [
        PROJECT_ROOT.parent / "Training",
        PROJECT_ROOT.parent,
    ]
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        matched = [
            child
            for child in candidate.iterdir()
            if child.is_dir() and normalize_class_name(child.name, mapping) is not None
        ]
        if matched:
            return candidate
    return None


def copy_source_folder_to_raw(source_dir: Path, destination: Path) -> int:
    """Copy already-extracted class folders into dataset/raw/ without altering originals."""
    mapping = load_class_mapping()
    destination.mkdir(parents=True, exist_ok=True)
    target_root = destination / source_dir.name if source_dir.name.lower() in {"training", "testing"} else destination
    target_root.mkdir(parents=True, exist_ok=True)

    copied = 0
    for child in sorted(source_dir.iterdir()):
        if not child.is_dir():
            continue
        canonical = normalize_class_name(child.name, mapping)
        if canonical is None:
            continue
        dst_class_dir = target_root / child.name
        dst_class_dir.mkdir(parents=True, exist_ok=True)
        for src_file in sorted(child.rglob("*")):
            if not src_file.is_file():
                continue
            rel = src_file.relative_to(child)
            dst_file = dst_class_dir / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            if not dst_file.exists():
                shutil.copy2(src_file, dst_file)
                copied += 1
    return copied


def discover_class_folders(raw_dir: Path) -> list[tuple[Path, str]]:
    """Automatically discover all directories inside raw_dir matching known class names."""
    mapping = load_class_mapping()
    discovered: list[tuple[Path, str]] = []

    for candidate in sorted(raw_dir.rglob("*")):
        if not candidate.is_dir():
            continue
        canonical = normalize_class_name(candidate.name, mapping)
        if canonical is None:
            continue
        has_files = any(p.is_file() for p in candidate.iterdir())
        if has_files:
            discovered.append((candidate, canonical))

    return discovered


def summarize_raw_dataset(raw_dir: Path) -> dict[str, object]:
    """Print folder structure and file counts for dataset/raw/."""
    prep_cfg = load_preprocessing_config()
    supported_exts = set(e.lower() for e in prep_cfg["cleaning"]["supported_extensions"])
    discovered = discover_class_folders(raw_dir)

    if not discovered:
        raise RuntimeError(f"No valid class folders found under {raw_dir}")

    print("\n=== Discovered Raw Dataset Structure ===")
    print(f"Root: {to_project_relative(raw_dir)}")

    per_class_counts: Counter[str] = Counter()
    per_folder_counts: list[dict[str, object]] = []
    extension_counts: Counter[str] = Counter()
    non_image_files = 0

    for folder_path, canonical_class in discovered:
        files = [p for p in sorted(folder_path.rglob("*")) if p.is_file()]
        img_files = [p for p in files if p.suffix.lower() in supported_exts]
        non_image_files += len(files) - len(img_files)
        for p in img_files:
            extension_counts[p.suffix.lower()] += 1
        per_class_counts[canonical_class] += len(img_files)
        per_folder_counts.append(
            {
                "folder": to_project_relative(folder_path),
                "canonical_class": canonical_class,
                "image_files": len(img_files),
                "total_files": len(files),
            }
        )
        print(f"  - {to_project_relative(folder_path)} -> {canonical_class} ({len(img_files)} images)")

    total_images = sum(per_class_counts.values())
    print("\n=== Raw Image Counts by Canonical Class ===")
    for cls_name, count in sorted(per_class_counts.items()):
        print(f"  {cls_name:<12}: {count}")
    print(f"  {'TOTAL':<12}: {total_images}")
    print(f"  Extensions  : {dict(extension_counts)}")
    if non_image_files:
        print(f"  Non-image files ignored: {non_image_files}")

    return {
        "folders": per_folder_counts,
        "per_class_counts": dict(sorted(per_class_counts.items())),
        "total_images": total_images,
        "extensions": dict(extension_counts),
        "non_image_files": non_image_files,
    }


def extract_dataset(zip_path: Path | None = None, force_copy: bool = False) -> dict[str, object]:
    """Ensure dataset/raw/ is populated safely without modifying originals."""
    ensure_project_dirs()

    existing_folders = discover_class_folders(RAW_DIR) if RAW_DIR.exists() else []
    if existing_folders and not force_copy and zip_path is None:
        print(f"[INFO] Raw dataset already present in {to_project_relative(RAW_DIR)}. Skipping extraction.")
        return summarize_raw_dataset(RAW_DIR)

    found_zip = find_zip_file(zip_path)
    if found_zip is not None:
        print(f"[INFO] Found ZIP archive: {found_zip}")
        print(f"[INFO] Safely extracting into: {to_project_relative(RAW_DIR)}")
        count = safe_extract_zip(found_zip, RAW_DIR)
        print(f"[INFO] Extracted {count} files safely.")
        summary = summarize_raw_dataset(RAW_DIR)
        summary["ingestion_source"] = f"zip:{found_zip.name}"
        return summary

    extracted_source = find_extracted_source_dir()
    if extracted_source is not None:
        print(
            f"[INFO] ZIP archive '{DEFAULT_ZIP_NAME}' not found; detected already-extracted "
            f"organizer dataset folder: {extracted_source}"
        )
        print(
            f"[INFO] Copying class folders into {to_project_relative(RAW_DIR)} "
            "(original files remain untouched)."
        )
        copied = copy_source_folder_to_raw(extracted_source, RAW_DIR)
        print(f"[INFO] Copied {copied} files into {to_project_relative(RAW_DIR)}.")
        summary = summarize_raw_dataset(RAW_DIR)
        summary["ingestion_source"] = f"directory_copy:{extracted_source.name}"
        return summary

    raise FileNotFoundError(
        f"Neither '{DEFAULT_ZIP_NAME}' nor an extracted class-folder dataset was found. "
        "Please place the ZIP in the workspace or pass --zip-path."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract Mars-Shot-X Brain MRI dataset safely.")
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=None,
        help="Optional explicit path to Mars-Shot-X-Dataset--main.zip",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run copy/extraction even if dataset/raw/ already contains class folders.",
    )
    args = parser.parse_args()

    try:
        extract_dataset(zip_path=args.zip_path, force_copy=args.force)
    except Exception as exc:
        print(f"[ERROR] Dataset extraction failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
