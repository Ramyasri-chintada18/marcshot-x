"""Pytest suite for tumor score calculation, abnormality flagging, and threshold boundaries."""

from __future__ import annotations

import numpy as np
import pytest

from ml_model.flagging import (
    STATUS_FLAGGED,
    STATUS_NOT_FLAGGED,
    calculate_tumor_score,
    evaluate_thresholds,
    flag_abnormality,
    get_flag_label,
    select_optimal_threshold,
)


def test_calculate_tumor_score_standard() -> None:
    scores = {"glioma": 0.60, "meningioma": 0.15, "notumor": 0.20, "pituitary": 0.05}
    assert calculate_tumor_score(scores) == pytest.approx(0.80, abs=1e-6)


def test_calculate_tumor_score_missing_key_raises() -> None:
    with pytest.raises(ValueError):
        calculate_tumor_score({"glioma": 0.5, "notumor": 0.5})


def test_flag_abnormality_boundaries() -> None:
    assert flag_abnormality(0.50, threshold=0.50) is True
    assert flag_abnormality(0.4999, threshold=0.50) is False
    assert flag_abnormality(0.0, threshold=0.50) is False
    assert flag_abnormality(1.0, threshold=1.0) is True
    assert get_flag_label(True) == STATUS_FLAGGED
    assert get_flag_label(False) == STATUS_NOT_FLAGGED


def test_flag_abnormality_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        flag_abnormality(0.5, threshold=1.5)
    with pytest.raises(ValueError):
        flag_abnormality(float("nan"), threshold=0.5)


def test_threshold_evaluation_and_selection_synthetic() -> None:
    # Clearly labeled synthetic fixture (NOT actual MRI results)
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.10, 0.20, 0.35, 0.60, 0.45, 0.70, 0.85, 0.95])
    df = evaluate_thresholds(y_true, scores, thresholds=[0.3, 0.4, 0.5, 0.7])
    assert len(df) == 4
    assert {"threshold", "sensitivity", "specificity", "fp", "fn", "binary_f1"}.issubset(df.columns)
    thr, rationale = select_optimal_threshold(df, min_specificity=0.75)
    assert 0.0 <= thr <= 1.0
    assert "validation data" in rationale.lower()
