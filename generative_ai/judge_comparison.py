"""Compare LLM-as-Judge scores against completed manual human evaluations.

If human evaluation fields in `evaluation/manual_review.csv` are still empty,
reports comparison status honestly as `PENDING_HUMAN_EVALUATION` without
fabricating any agreement metrics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, precision_score, recall_score

from generative_ai.config import (
    JUDGE_COMPARISON_CSV,
    MANUAL_REVIEW_CSV,
    QUALITY_PASS_MIN_SCORE,
    SUMMARY_SCORES_JSON,
)

CRITERIA = ("accuracy", "completeness", "no_invented_findings", "clarity", "cautious_wording")


def compare_judge_with_human(
    manual_csv: Path = MANUAL_REVIEW_CSV,
    judge_json: Path = SUMMARY_SCORES_JSON,
    output_csv: Path = JUDGE_COMPARISON_CSV,
) -> dict[str, Any]:
    """Compute agreement statistics between LLM judge and completed human ratings."""
    if not manual_csv.is_file():
        return {"status": "PENDING_HUMAN_EVALUATION", "reason": f"Missing {manual_csv}"}
    if not judge_json.is_file():
        return {"status": "PENDING_JUDGE_SCORES", "reason": f"Missing {judge_json}"}

    human_df = pd.read_csv(manual_csv)
    judge_raw = json.loads(judge_json.read_text(encoding="utf-8"))
    judge_rows = judge_raw.get("results", judge_raw) if isinstance(judge_raw, dict) else judge_raw
    judge_by_id = {str(r.get("image_id")): r for r in judge_rows if isinstance(r, dict) and r.get("judge")}

    # Require actual completed human totals
    human_cols = [f"human_{c}_score" for c in CRITERIA]
    completed = human_df.dropna(subset=human_cols, how="any").copy()
    if completed.empty:
        placeholder = pd.DataFrame(
            columns=[
                "summary_id",
                "image_id",
                "human_total",
                "judge_total",
                "abs_diff",
                "human_pass",
                "judge_pass",
                "diagnosis_note",
            ]
        )
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        placeholder.to_csv(output_csv, index=False)
        return {
            "status": "PENDING_HUMAN_EVALUATION",
            "completed_reviews": 0,
            "total_review_rows": int(len(human_df)),
            "output_csv": str(output_csv),
            "note": "No completed human review scores found. Human scores must NOT be fabricated.",
        }

    comp_rows: list[dict[str, Any]] = []
    criterion_diffs: dict[str, list[float]] = {c: [] for c in CRITERIA}
    human_totals: list[int] = []
    judge_totals: list[int] = []
    human_pass_list: list[int] = []
    judge_pass_list: list[int] = []
    human_hal_list: list[int] = []
    judge_hal_list: list[int] = []

    for row in completed.itertuples():
        img_id = str(row.image_id)
        j_rec = judge_by_id.get(img_id)
        if not j_rec:
            continue
        judge = j_rec["judge"]
        h_scores = {c: int(float(getattr(row, f"human_{c}_score"))) for c in CRITERIA}
        j_scores = {c: int(judge[c]) for c in CRITERIA}

        h_tot = sum(h_scores.values())
        j_tot = sum(j_scores.values())
        diff = j_tot - h_tot
        h_pass = int(h_tot >= QUALITY_PASS_MIN_SCORE)
        j_pass = int(judge.get("quality_gate_status") == "PASS")

        h_unsup_text = str(getattr(row, "unsupported_claims", "") or "").strip()
        h_has_hal = int(bool(h_unsup_text and h_unsup_text.lower() != "nan"))
        j_has_hal = int(bool(judge.get("unsupported_claims")))

        note = "aligned"
        if diff >= 3:
            note = "judge_too_lenient"
        elif diff <= -3:
            note = "judge_too_strict"
        if h_has_hal == 1 and j_has_hal == 0:
            note = "judge_missed_hallucination"

        for c in CRITERIA:
            criterion_diffs[c].append(abs(j_scores[c] - h_scores[c]))

        human_totals.append(h_tot)
        judge_totals.append(j_tot)
        human_pass_list.append(h_pass)
        judge_pass_list.append(j_pass)
        human_hal_list.append(h_has_hal)
        judge_hal_list.append(j_has_hal)

        comp_rows.append(
            {
                "summary_id": row.summary_id,
                "image_id": img_id,
                "human_total": h_tot,
                "judge_total": j_tot,
                "abs_diff": abs(diff),
                "signed_diff": diff,
                "human_pass": bool(h_pass),
                "judge_pass": bool(j_pass),
                "human_flagged_hallucination": bool(h_has_hal),
                "judge_flagged_hallucination": bool(j_has_hal),
                "diagnosis_note": note,
            }
        )

    out_df = pd.DataFrame(comp_rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)

    if len(comp_rows) == 0:
        return {"status": "NO_OVERLAPPING_IDS", "completed_reviews": 0, "output_csv": str(output_csv)}

    mae = float(np.mean(np.abs(np.array(judge_totals) - np.array(human_totals))))
    pf_agree = float(np.mean(np.array(human_pass_list) == np.array(judge_pass_list))) * 100.0
    corr = None
    if len(comp_rows) >= 3 and len(set(human_totals)) > 1 and len(set(judge_totals)) > 1:
        corr = round(float(spearmanr(human_totals, judge_totals).statistic), 4)
    kappa = None
    if len(comp_rows) >= 2 and len(set(human_totals + judge_totals)) > 1:
        kappa = round(float(cohen_kappa_score(human_totals, judge_totals, weights="quadratic")), 4)

    hal_prec = float(precision_score(human_hal_list, judge_hal_list, zero_division=0)) if any(human_hal_list) else None
    hal_rec = float(recall_score(human_hal_list, judge_hal_list, zero_division=0)) if any(human_hal_list) else None

    return {
        "status": "COMPLETED",
        "compared_count": len(comp_rows),
        "mean_absolute_error": round(mae, 4),
        "criterion_mae": {c: round(float(np.mean(v)), 4) for c, v in criterion_diffs.items()},
        "pass_fail_agreement_pct": round(pf_agree, 2),
        "spearman_correlation": corr,
        "weighted_cohens_kappa": kappa,
        "hallucination_detection_precision": round(hal_prec, 4) if hal_prec is not None else None,
        "hallucination_detection_recall": round(hal_rec, 4) if hal_rec is not None else None,
        "output_csv": str(output_csv),
    }


if __name__ == "__main__":
    print(json.dumps(compare_judge_with_human(), indent=2))
