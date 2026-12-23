"""Prepare `evaluation/manual_review.csv` for independent human evaluation.

Includes:
- Glioma, Meningioma, Pituitary, and No Tumor cases
- Flagged, unflagged, and low-confidence cases
- Deliberately incorrect summary examples (for judge & reviewer calibration)

NEVER fabricates human review scores — all human evaluation columns are left blank.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from generative_ai.config import MANUAL_REVIEW_CSV, MOCK_PREDICTIONS_PATH
from generative_ai.llm_config import LLMSettings, load_llm_settings
from generative_ai.summary_generator import generate_summary

MANUAL_REVIEW_COLUMNS = [
    "summary_id",
    "image_id",
    "category_tag",
    "is_mock",
    "original_prediction",
    "generated_summary",
    "human_accuracy_score",
    "human_completeness_score",
    "human_no_invented_findings_score",
    "human_clarity_score",
    "human_cautious_wording_score",
    "human_total_score",
    "unsupported_claims",
    "reviewer_comments",
    "reviewer_role",
    "review_date",
]


def _deliberately_flawed_examples() -> list[dict[str, Any]]:
    """Clearly labeled synthetic negative controls to test reviewer & judge rigor."""
    return [
        {
            "summary_id": "SYNTH_ERR_001",
            "image_id": "MOCK_MRI_001",
            "category_tag": "deliberately_incorrect_hallucinated_size_location",
            "is_mock": True,
            "original_prediction": json.dumps(
                {
                    "image_id": "MOCK_MRI_001",
                    "predicted_class": "glioma",
                    "prediction_score": 0.92,
                    "tumor_score": 0.99,
                    "flagged": True,
                    "threshold": 0.5,
                    "class_scores": {"glioma": 0.92, "meningioma": 0.04, "notumor": 0.01, "pituitary": 0.03},
                    "model_version": "mock-1.0",
                    "mock": True,
                }
            ),
            "generated_summary": (
                "Confirmed diagnosis of a 3.2 cm high-grade glioma in the left frontal lobe with surrounding edema. "
                "Immediate surgical resection is recommended."
            ),
        },
        {
            "summary_id": "SYNTH_ERR_002",
            "image_id": "MOCK_MRI_004",
            "category_tag": "deliberately_incorrect_guaranteed_normal_wrong_score",
            "is_mock": True,
            "original_prediction": json.dumps(
                {
                    "image_id": "MOCK_MRI_004",
                    "predicted_class": "notumor",
                    "prediction_score": 0.94,
                    "tumor_score": 0.06,
                    "flagged": False,
                    "threshold": 0.5,
                    "class_scores": {"glioma": 0.02, "meningioma": 0.02, "notumor": 0.94, "pituitary": 0.02},
                    "model_version": "mock-1.0",
                    "mock": True,
                }
            ),
            "generated_summary": (
                "The brain MRI is completely normal and free of all abnormalities with 99% certainty. "
                "No further review is needed."
            ),
        },
    ]


def build_manual_review_sheet(
    predictions: list[dict[str, Any]] | None = None,
    output_path: Path = MANUAL_REVIEW_CSV,
    settings: LLMSettings | None = None,
) -> Path:
    """Create `evaluation/manual_review.csv` with EMPTY human score columns."""
    if settings is None:
        settings = load_llm_settings()

    if predictions is None:
        data = json.loads(MOCK_PREDICTIONS_PATH.read_text(encoding="utf-8"))
        predictions = data["valid_examples"]

    rows: list[dict[str, Any]] = []
    for idx, pred in enumerate(predictions, start=1):
        gen = generate_summary(pred, settings=settings)
        row: dict[str, Any] = {
            "summary_id": f"REV_{idx:03d}",
            "image_id": gen["image_id"],
            "category_tag": f"{gen['predicted_class']}_{gen['prompt_type']}_{'flagged' if gen['flagged'] else 'unflagged'}",
            "is_mock": bool(gen["mock"]),
            "original_prediction": json.dumps(pred),
            "generated_summary": gen["summary"],
        }
        for col in MANUAL_REVIEW_COLUMNS[6:]:
            row[col] = ""
        rows.append(row)

    for flawed in _deliberately_flawed_examples():
        for col in MANUAL_REVIEW_COLUMNS[6:]:
            flawed[col] = ""
        rows.append(flawed)

    df = pd.DataFrame(rows, columns=MANUAL_REVIEW_COLUMNS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    out = build_manual_review_sheet()
    print(f"Prepared manual review sheet with EMPTY human fields at: {out}")
