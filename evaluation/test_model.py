"""Independent held-out test-set evaluation script for NeuroAssist AI.

Usage (from project root):
    python -m evaluation.test_model

Requirements:
- Uses ONLY ``dataset/splits/test.csv`` prepared by Member 1.
- Loads trained weights from ``ml_model/weights/brain_mri_model.pth`` via ``ModelService``.
- Does NOT tune the model or flagging threshold on test data.
- Writes real results into ``evaluation/results/``:
  - ``classification_metrics.json``
  - ``flagging_metrics.json``
  - ``confusion_matrix.png``
- Exits cleanly with an informative message if prerequisites are missing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

import numpy as np

from backend.config import get_settings
from backend.services.image_service import ImageService
from backend.services.model_service import ModelService
from backend.utils.exceptions import DatasetNotReadyError, ModelUnavailableError
from evaluation.metrics import (
    compute_classification_metrics,
    compute_flagging_metrics,
    save_confusion_matrix_plot,
)


def run_held_out_evaluation() -> int:
    settings = get_settings()
    settings.mock_mode = False  # Evaluation must NEVER run in mock mode

    image_service = ImageService(settings=settings)
    model_service = ModelService(settings=settings)

    try:
        entries = image_service.get_evaluation_test_entries()
    except DatasetNotReadyError as exc:
        print(f"[BLOCKED] {exc.message}")
        return 1

    if not model_service.load_model():
        print(
            f"[BLOCKED] {model_service.load_error or 'Model could not be loaded.'}"
        )
        return 1

    class_mapping = settings.get_class_mapping()
    ordered_indices = sorted(int(k) for k in class_mapping.keys())
    class_names = [class_mapping[str(i)] for i in ordered_indices]
    label_to_idx = {name.lower(): idx for idx, name in enumerate(class_names)}

    y_true: List[int] = []
    y_pred: List[int] = []
    y_probs_list: List[List[float]] = []
    y_true_bin: List[int] = []
    y_flagged: List[int] = []
    tumor_scores: List[float] = []

    skipped = 0
    for entry in entries:
        gt_label = (entry._ground_truth_label or "").lower().replace(" ", "").replace("_", "")
        if gt_label not in label_to_idx or not entry.image_path.is_file():
            skipped += 1
            continue

        try:
            out = model_service.predict_image(entry.image_id, entry.image_path)
        except ModelUnavailableError as exc:
            print(f"[BLOCKED] {exc.message}")
            return 1

        y_true.append(label_to_idx[gt_label])
        y_pred.append(label_to_idx[out.predicted_class.lower()])
        y_probs_list.append([out.class_scores.get(name, 0.0) for name in class_names])
        y_true_bin.append(0 if gt_label == "notumor" else 1)
        y_flagged.append(1 if out.flagged else 0)
        tumor_scores.append(out.tumor_score)

    if not y_true:
        print("[BLOCKED] No valid labeled images found on disk for held-out evaluation.")
        return 1

    cls_metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
        y_probs=np.asarray(y_probs_list, dtype=float),
    )
    flag_metrics = compute_flagging_metrics(
        y_true_binary=y_true_bin,
        y_flagged=y_flagged,
        tumor_scores=tumor_scores,
        threshold=model_service.flagging_threshold,
    )
    cls_metrics["skipped_images"] = skipped
    cls_metrics["model_version"] = model_service.model_version
    flag_metrics["model_version"] = model_service.model_version

    eval_dir: Path = settings.evaluation_dir
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "classification_metrics.json").write_text(
        json.dumps(cls_metrics, indent=2), encoding="utf-8"
    )
    (eval_dir / "flagging_metrics.json").write_text(
        json.dumps(flag_metrics, indent=2), encoding="utf-8"
    )
    save_confusion_matrix_plot(
        cls_metrics["confusion_matrix"],
        class_names,
        eval_dir / "confusion_matrix.png",
    )

    print(
        f"[OK] Evaluated {len(y_true)} held-out test images (skipped={skipped}). "
        f"Saved results to {eval_dir}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(run_held_out_evaluation())
