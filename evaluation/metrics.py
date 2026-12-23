"""Independent classification, abnormality flagging, and plotting metrics helpers.

Used by ``evaluation/test_model.py`` on the held-out test split only.
Never fabricates or hardcodes performance metrics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    y_probs: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute 4-class classification metrics from real held-out labels."""
    if len(y_true) == 0:
        raise ValueError("Cannot compute classification metrics on an empty dataset.")

    labels = list(range(len(class_names)))
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_p = float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))

    per_p, per_r, per_f1, support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, zero_division=0
    )
    per_class: Dict[str, Dict[str, Any]] = {}
    for idx, name in enumerate(class_names):
        per_class[name] = {
            "precision": round(float(per_p[idx]), 4),
            "recall": round(float(per_r[idx]), 4),
            "f1_score": round(float(per_f1[idx]), 4),
            "support": int(support[idx]),
        }

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels).tolist()

    roc_auc_ovr: Optional[float] = None
    if y_probs is not None and len(np.unique(y_true_arr)) == len(class_names):
        try:
            roc_auc_ovr = round(
                float(roc_auc_score(y_true_arr, y_probs, multi_class="ovr", average="macro")),
                4,
            )
        except ValueError:
            roc_auc_ovr = None

    return {
        "evaluated_images": int(len(y_true_arr)),
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "roc_auc_macro_ovr": roc_auc_ovr,
        "per_class": per_class,
        "class_names": list(class_names),
        "confusion_matrix": cm,
        "patient_level_split_warning": (
            "Individual MRI images lack patient-level identifiers; "
            "potential patient-overlap leakage cannot be ruled out."
        ),
    }


def compute_flagging_metrics(
    y_true_binary: Sequence[int],
    y_flagged: Sequence[int],
    tumor_scores: Optional[Sequence[float]] = None,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute binary abnormality flagging metrics (1 = tumor, 0 = notumor)."""
    if len(y_true_binary) == 0:
        raise ValueError("Cannot compute flagging metrics on an empty dataset.")

    yt = np.asarray(y_true_binary, dtype=int)
    yp = np.asarray(y_flagged, dtype=int)

    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    roc_auc: Optional[float] = None
    if tumor_scores is not None and len(np.unique(yt)) == 2:
        try:
            roc_auc = round(float(roc_auc_score(yt, np.asarray(tumor_scores, dtype=float))), 4)
        except ValueError:
            roc_auc = None

    return {
        "evaluated_images": int(len(yt)),
        "threshold": round(float(threshold), 4),
        "precision": round(precision, 4),
        "recall_sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "roc_auc": roc_auc,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def save_confusion_matrix_plot(
    cm: List[List[int]],
    class_names: Sequence[str],
    output_path: Path,
    title: str = "NeuroAssist AI — Held-Out Test Confusion Matrix",
) -> Path:
    """Render and save a clean confusion matrix PNG using Matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = np.asarray(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Actual Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = matrix.max() / 2.0 if matrix.size > 0 else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                format(matrix[i, j], "d"),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > thresh else "black",
                fontsize=11,
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
