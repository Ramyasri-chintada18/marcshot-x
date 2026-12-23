"""Abnormality flagging logic and validation-only threshold selection.

Combines the three tumor-class prediction scores into a single screening score:
    tumor_score = glioma_score + meningioma_score + pituitary_score

An MRI is flagged for radiologist review when ``tumor_score >= threshold``.
Unflagged images are NEVER described as "confirmed medically normal".
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score

from ml_model.config import get_normal_api_key, get_tumor_api_keys

STATUS_FLAGGED = "Flagged for review"
STATUS_NOT_FLAGGED = "Not flagged by the model"


def calculate_tumor_score(
    class_scores: dict[str, float],
    tumor_keys: Sequence[str] | None = None,
) -> float:
    """Compute combined tumor-class prediction score from per-class scores.

    Args:
        class_scores: Mapping from lowercase API class key to score in ``[0, 1]``.
        tumor_keys: Optional override; defaults to classes mapped to binary label 1
            in ``configs/class_mapping.json``.

    Returns:
        Combined tumor score clamped to ``[0.0, 1.0]``.
    """
    if tumor_keys is None:
        tumor_keys = get_tumor_api_keys()
    normalized_scores = {str(k).lower().replace(" ", ""): float(v) for k, v in class_scores.items()}
    missing = [k for k in tumor_keys if k not in normalized_scores]
    if missing:
        raise ValueError(f"class_scores missing required tumor class key(s): {missing}")
    score = sum(normalized_scores[k] for k in tumor_keys)
    return float(max(0.0, min(1.0, score)))


def flag_abnormality(tumor_score: float, threshold: float = 0.5) -> bool:
    """Return True if ``tumor_score >= threshold`` (flagged for radiologist review)."""
    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError(f"Threshold must be within [0.0, 1.0], got {threshold}")
    if not np.isfinite(float(tumor_score)):
        raise ValueError(f"tumor_score must be finite, got {tumor_score}")
    return bool(float(tumor_score) >= float(threshold))


def get_flag_label(flagged: bool) -> str:
    """Return clear, clinically safe review wording for a flagging decision."""
    return STATUS_FLAGGED if flagged else STATUS_NOT_FLAGGED


def compute_binary_metrics_at_threshold(
    y_binary_true: Sequence[int] | np.ndarray,
    tumor_scores: Sequence[float] | np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute binary tumor-flagging metrics for a single threshold."""
    y_true = np.asarray(y_binary_true, dtype=int)
    scores = np.asarray(tumor_scores, dtype=float)
    y_pred = (scores >= float(threshold)).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    return {
        "threshold": round(float(threshold), 4),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "precision": round(precision, 4),
        "binary_f1": round(f1, 4),
        "youden_j": round(sensitivity + specificity - 1.0, 4),
    }


def evaluate_thresholds(
    y_binary_true: Sequence[int] | np.ndarray,
    tumor_scores: Sequence[float] | np.ndarray,
    thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Evaluate sensitivity/specificity trade-offs across candidate thresholds (validation ONLY)."""
    if thresholds is None:
        thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    rows = [compute_binary_metrics_at_threshold(y_binary_true, tumor_scores, thr) for thr in thresholds]
    return pd.DataFrame(rows)


def select_optimal_threshold(
    threshold_df: pd.DataFrame,
    min_specificity: float = 0.80,
) -> tuple[float, str]:
    """Select a screening threshold on validation data balancing high sensitivity & specificity.

    Prioritizes minimizing missed tumors (maximizing sensitivity) among thresholds
    that maintain at least ``min_specificity``. If none meet ``min_specificity``,
    falls back to maximizing Youden's J (sensitivity + specificity - 1).
    """
    if threshold_df.empty:
        raise ValueError("threshold_df must not be empty.")

    eligible = threshold_df[threshold_df["specificity"] >= min_specificity]
    if not eligible.empty:
        best = eligible.sort_values(
            by=["sensitivity", "specificity", "binary_f1"],
            ascending=[False, False, False],
        ).iloc[0]
        rationale = (
            f"Selected threshold {best['threshold']:.2f} on validation data: highest sensitivity "
            f"({best['sensitivity']:.4f}) with specificity >= {min_specificity:.2f} "
            f"(specificity={best['specificity']:.4f}, FN={int(best['fn'])}, FP={int(best['fp'])})."
        )
        return float(best["threshold"]), rationale

    best = threshold_df.sort_values(
        by=["youden_j", "sensitivity", "specificity"],
        ascending=[False, False, False],
    ).iloc[0]
    rationale = (
        f"Selected threshold {best['threshold']:.2f} on validation data via Youden's J fallback "
        f"(no threshold met specificity >= {min_specificity:.2f}): sensitivity={best['sensitivity']:.4f}, "
        f"specificity={best['specificity']:.4f}, FN={int(best['fn'])}, FP={int(best['fp'])}."
    )
    return float(best["threshold"]), rationale


def get_normal_score_key() -> str:
    """Expose normal class API key from single-source config."""
    return get_normal_api_key()
