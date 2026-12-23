"""Validation script for Baseline CNN and ResNet18 checkpoints (Member 2).

Evaluates strictly on ``dataset/splits/validation.csv`` — never touches ``test.csv``.
Calculates multi-class metrics, binary tumor flagging metrics, threshold trade-offs,
ROC-AUC, inference time, and model size, and saves plots & JSON reports.

Usage:
    python -m ml_model.validate --model resnet18 --weights ml_model/weights/best_model.pth
    python -m ml_model.validate --model baseline_cnn --weights ml_model/weights/baseline_cnn.pth
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from data_pipeline.data_loader import BrainMRIDataset
from data_pipeline.preprocessing import get_eval_transforms
from ml_model.config import (
    BASELINE_CNN_WEIGHTS,
    BEST_MODEL_WEIGHTS,
    PROJECT_ROOT,
    TRAINING_GRAPHS_DIR,
    VALIDATION_METRICS_JSON,
    VAL_CSV,
    ensure_ml_dirs,
    get_api_class_names,
    get_tumor_api_keys,
    load_class_mapping,
    load_model_config,
    save_json,
)
from ml_model.flagging import (
    compute_binary_metrics_at_threshold,
    evaluate_thresholds,
    select_optimal_threshold,
)
from ml_model.models import build_model
from ml_model.utils.device import get_device
from ml_model.utils.visualization import (
    plot_class_metrics,
    plot_confusion_matrix,
    plot_roc_curves,
    plot_threshold_tradeoff,
)


def load_checkpoint_model(weights_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load model weights and checkpoint metadata independently for evaluation."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    arch = ckpt["architecture"]
    num_classes = len(ckpt["class_mapping"]["idx_to_class"])
    dropout = float(ckpt.get("dropout", 0.3))
    # Never download external weights when restoring saved state_dict.
    model = build_model(architecture=arch, num_classes=num_classes, pretrained=False, dropout=dropout)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


@torch.no_grad()
def evaluate_checkpoint(
    weights_path: Path,
    model_label: str | None = None,
    device_pref: str = "auto",
    batch_size: int = 32,
    num_workers: int = 0,
    min_specificity: float = 0.80,
) -> dict[str, Any]:
    """Run full validation evaluation and generate plots for one checkpoint."""
    ensure_ml_dirs()
    device = get_device(device_pref)
    model, ckpt = load_checkpoint_model(weights_path, device)
    arch = ckpt["architecture"]
    name = model_label or arch

    class_mapping = load_class_mapping()
    api_classes = get_api_class_names(class_mapping)
    tumor_keys = get_tumor_api_keys(class_mapping)
    tumor_indices = [i for i, k in enumerate(api_classes) if k in tumor_keys]

    val_ds = BrainMRIDataset(manifest_csv=VAL_CSV, transform=get_eval_transforms(), root_dir=PROJECT_ROOT, use_processed=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    y_true: list[int] = []
    y_binary: list[int] = []
    all_probs: list[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for batch in val_loader:
        images = batch["image"].to(device, non_blocking=True)
        logits = model(images)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        y_true.extend(batch["label"].tolist())
        y_binary.extend(batch["binary_label"].tolist())

    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_total_sec = time.perf_counter() - t0

    probs_arr = np.vstack(all_probs)
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = probs_arr.argmax(axis=1)
    y_bin_arr = np.asarray(y_binary, dtype=int)
    tumor_scores = np.clip(probs_arr[:, tumor_indices].sum(axis=1), 0.0, 1.0)

    # Multi-class metrics
    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(y_true_arr, y_pred_arr, average="macro", zero_division=0)
    p_cls, r_cls, f_cls, sup_cls = precision_recall_fscore_support(y_true_arr, y_pred_arr, labels=list(range(len(api_classes))), zero_division=0)
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(len(api_classes))))

    per_class = {
        api_classes[i]: {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1": round(float(f_cls[i]), 4),
            "support": int(sup_cls[i]),
        }
        for i in range(len(api_classes))
    }

    # ROC-AUC
    try:
        macro_roc_auc = float(roc_auc_score(y_true_arr, probs_arr, multi_class="ovr", average="macro"))
    except ValueError:
        macro_roc_auc = None
    try:
        binary_roc_auc = float(roc_auc_score(y_bin_arr, tumor_scores))
    except ValueError:
        binary_roc_auc = None

    # Flagging threshold sweep on validation data ONLY
    model_cfg = load_model_config()
    candidates = model_cfg.get("flagging", {}).get("candidate_thresholds")
    thr_df = evaluate_thresholds(y_bin_arr, tumor_scores, thresholds=candidates)
    selected_thr, thr_rationale = select_optimal_threshold(thr_df, min_specificity=min_specificity)
    binary_at_default = compute_binary_metrics_at_threshold(y_bin_arr, tumor_scores, 0.5)
    binary_at_selected = compute_binary_metrics_at_threshold(y_bin_arr, tumor_scores, selected_thr)

    # Save plots
    cm_path = plot_confusion_matrix(cm, api_classes, name, TRAINING_GRAPHS_DIR / f"{name}_confusion_matrix.png")
    cls_path = plot_class_metrics(per_class, name, TRAINING_GRAPHS_DIR / f"{name}_class_metrics.png")
    roc_path = plot_roc_curves(y_true_arr, probs_arr, api_classes, y_bin_arr, tumor_scores, name, TRAINING_GRAPHS_DIR / f"{name}_roc_curves.png")
    thr_path = plot_threshold_tradeoff(thr_df, selected_thr, TRAINING_GRAPHS_DIR / f"{name}_threshold_tradeoff.png")
    thr_csv_path = TRAINING_GRAPHS_DIR / f"{name}_threshold_table.csv"
    thr_df.to_csv(thr_csv_path, index=False)

    model_size_mb = round(weights_path.stat().st_size / (1024 * 1024), 2)
    avg_infer_ms = round((infer_total_sec / max(1, len(val_ds))) * 1000.0, 3)

    metrics = {
        "model_name": name,
        "architecture": arch,
        "weights_path": str(weights_path.relative_to(PROJECT_ROOT)).replace("\\", "/") if weights_path.is_relative_to(PROJECT_ROOT) else str(weights_path),
        "model_size_mb": model_size_mb,
        "validation_samples": int(len(val_ds)),
        "avg_inference_ms_per_image": avg_infer_ms,
        "device": str(device),
        "val_accuracy": round(acc, 4),
        "macro_precision": round(float(prec_m), 4),
        "macro_recall": round(float(rec_m), 4),
        "macro_f1": round(float(f1_m), 4),
        "macro_roc_auc_ovr": round(macro_roc_auc, 4) if macro_roc_auc is not None else None,
        "binary_roc_auc": round(binary_roc_auc, 4) if binary_roc_auc is not None else None,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_order": api_classes,
        "binary_flagging_default_0_5": binary_at_default,
        "binary_flagging_selected": binary_at_selected,
        "selected_threshold": selected_thr,
        "threshold_rationale": thr_rationale,
        "plots": {
            "confusion_matrix": str(cm_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "class_metrics": str(cls_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "roc_curves": str(roc_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "threshold_tradeoff": str(thr_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "threshold_table_csv": str(thr_csv_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        },
        "note": "Evaluated strictly on dataset/splits/validation.csv. Held-out test.csv untouched.",
    }

    # Merge into reports/validation_metrics.json
    existing: dict[str, Any] = {}
    if VALIDATION_METRICS_JSON.is_file():
        try:
            existing = json.loads(VALIDATION_METRICS_JSON.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing[name] = metrics
    save_json(existing, VALIDATION_METRICS_JSON)

    print(f"=== Validation Summary ({name}) ===")
    print(f"  Accuracy: {metrics['val_accuracy']:.4f} | Macro F1: {metrics['macro_f1']:.4f} | ROC-AUC (bin): {metrics['binary_roc_auc']}")
    print(f"  Selected threshold: {selected_thr:.2f} -> Sensitivity={binary_at_selected['sensitivity']:.4f}, Specificity={binary_at_selected['specificity']:.4f}, FN={binary_at_selected['fn']}, FP={binary_at_selected['fp']}")
    print(f"  Model size: {model_size_mb:.2f} MB | Avg inference: {avg_infer_ms:.3f} ms/img")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a trained NeuroAssist AI checkpoint on validation.csv.")
    parser.add_argument("--model", choices=["baseline_cnn", "resnet18"], default="resnet18")
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--min-specificity", type=float, default=0.80)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    weights = Path(args.weights) if args.weights else (
        BASELINE_CNN_WEIGHTS if args.model == "baseline_cnn" else BEST_MODEL_WEIGHTS
    )
    evaluate_checkpoint(
        weights_path=weights,
        model_label=args.model,
        device_pref=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        min_specificity=args.min_specificity,
    )
