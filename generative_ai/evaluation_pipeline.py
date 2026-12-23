"""End-to-end single & batch evaluation pipeline for NeuroAssist AI (Member 3).

Public API for Member 4 (FastAPI backend):
    ``run_summary_evaluation(prediction_data, ...)``

Batch CLI:
    python -m generative_ai.evaluation_pipeline --input generative_ai/examples/mock_predictions.json --limit 10

Guarantees:
- Records API failures explicitly instead of silently skipping them.
- Clearly separates mock results (`mock: true`) from real evaluation runs.
- Caches completed evaluations to avoid unnecessary duplicate API calls.
- Generates actual Matplotlib/Seaborn charts & Markdown reports strictly from executed results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from generative_ai.config import (
    EVAL_METRICS_JSON,
    EVAL_RESULTS_DIR,
    HALLUCINATION_REPORT_MD,
    MOCK_PREDICTIONS_PATH,
    REPORTS_DIR,
    SUMMARIES_CACHE_PATH,
    SUMMARY_EVAL_MD,
    SUMMARY_RESULTS_CSV,
    SUMMARY_SCORES_JSON,
    ensure_genai_dirs,
    save_json,
)
from generative_ai.factual_checks import check_factual_consistency
from generative_ai.hallucination_detector import detect_hallucinations
from generative_ai.llm_config import LLMSettings, load_llm_settings
from generative_ai.llm_judge import evaluate_summary
from generative_ai.summary_generator import generate_summary


def run_summary_evaluation(
    prediction_data: dict[str, Any],
    settings: LLMSettings | None = None,
    client: Any | None = None,
    use_llm_hallucination_audit: bool | None = None,
) -> dict[str, Any]:
    """Run generation -> factual check -> hallucination detection -> LLM-as-Judge on one item.

    Suitable for direct import into Member 4's FastAPI backend. Never triggers batch jobs.
    """
    if settings is None:
        settings = load_llm_settings()

    summary_res = generate_summary(prediction_data, settings=settings, client=client)
    factual_res = check_factual_consistency(prediction_data, summary_res["summary"])
    hallucination_res = detect_hallucinations(
        prediction_data,
        summary_res["summary"],
        use_llm=use_llm_hallucination_audit,
        settings=settings,
        client=client,
    )
    judge_res = evaluate_summary(
        prediction_data,
        summary_res["summary"],
        settings=settings,
        client=client,
    )

    return {
        "image_id": summary_res["image_id"],
        "summary_output": summary_res,
        "factual_check": factual_res,
        "hallucination_report": hallucination_res,
        "judge": judge_res,
        "quality_gate_status": judge_res["quality_gate_status"],
        "human_review_required": True,
        "mock": bool(summary_res["mock"] or judge_res["mock"]),
    }


def _cache_key(pred: dict[str, Any], settings: LLMSettings) -> str:
    raw = json.dumps({"pred": pred, "mock": settings.mock_mode, "gen": settings.generator_model, "judge": settings.judge_model}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _generate_charts(results: list[dict[str, Any]], is_mock_batch: bool) -> list[str]:
    valid = [r for r in results if r.get("status") == "ok"]
    if not valid:
        return []
    tag = " (MOCK — NOT REAL MODEL/LLM)" if is_mock_batch else ""
    saved: list[str] = []

    # 1. Criterion-wise average scores
    criteria = ["accuracy", "completeness", "no_invented_findings", "clarity", "cautious_wording"]
    avgs = [float(np.mean([r["judge"][c] for r in valid])) for c in criteria]
    p1 = EVAL_RESULTS_DIR / "criterion_averages.png"
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    bars = ax.bar([c.replace("_", "\n") for c in criteria], avgs, color="#1f77b4")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 5.6)
    ax.set_ylabel("Mean Score (out of 5)")
    ax.set_title(f"Criterion-Wise Average Judge Scores{tag}")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(p1, dpi=140, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # 2. Quality gate status counts
    statuses = [r["judge"]["quality_gate_status"] for r in valid]
    counts = {k: statuses.count(k) for k in ("PASS", "REVISE", "FAIL")}
    p2 = EVAL_RESULTS_DIR / "quality_gate_distribution.png"
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    colors = {"PASS": "#2ca02c", "REVISE": "#ff7f0e", "FAIL": "#d62728"}
    bars = ax.bar(list(counts.keys()), list(counts.values()), color=[colors[k] for k in counts])
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, str(int(b.get_height())), ha="center", va="bottom")
    ax.set_ylabel("Count")
    ax.set_title(f"Automated Quality Screening Results{tag}")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(p2, dpi=140, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # 3. Total score distribution
    totals = [r["judge"]["total_score"] for r in valid]
    p3 = EVAL_RESULTS_DIR / "total_score_distribution.png"
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    sns.histplot(totals, bins=range(0, 27), ax=ax, color="#4c78a8")
    ax.axvline(22, color="#2ca02c", linestyle="--", label="Pass (22)")
    ax.axvline(18, color="#ff7f0e", linestyle="--", label="Revise (18)")
    ax.set_xlabel("Total Score (out of 25)")
    ax.set_ylabel("Count")
    ax.set_title(f"Summary Total Score Distribution{tag}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(p3, dpi=140, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    return saved


def run_batch_evaluation(
    predictions: list[dict[str, Any]],
    limit: int | None = None,
    use_cache: bool = True,
    settings: LLMSettings | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Execute batch evaluation across predictions, recording failures explicitly."""
    ensure_genai_dirs()
    if settings is None:
        settings = load_llm_settings()

    if not settings.mock_mode:
        if any(bool(p.get("mock", False)) for p in predictions):
            raise ValueError(
                "MOCK_MODE is false, so mock predictions must NOT be submitted for real evaluation."
            )

    batch = predictions[:limit] if limit is not None else predictions
    cache: dict[str, Any] = {}
    if use_cache and SUMMARIES_CACHE_PATH.is_file():
        try:
            cache = json.loads(SUMMARIES_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    results: list[dict[str, Any]] = []
    failed_count = 0

    for pred in batch:
        key = _cache_key(pred, settings)
        if use_cache and key in cache:
            results.append(cache[key])
            continue
        try:
            item = run_summary_evaluation(pred, settings=settings, use_llm_hallucination_audit=False)
            item["status"] = "ok"
            results.append(item)
            if use_cache:
                cache[key] = item
        except Exception as exc:
            failed_count += 1
            results.append(
                {
                    "image_id": str(pred.get("image_id", "unknown")),
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "mock": settings.mock_mode or bool(pred.get("mock", False)),
                }
            )

    if use_cache and write_outputs:
        save_json(cache, SUMMARIES_CACHE_PATH)

    ok_results = [r for r in results if r.get("status") == "ok"]
    is_mock_batch = settings.mock_mode or any(bool(r.get("mock", False)) for r in ok_results)

    def _avg(fn: Any) -> float | None:
        return round(float(np.mean([fn(r) for r in ok_results])), 4) if ok_results else None

    hallucinated_count = sum(1 for r in ok_results if r["hallucination_report"]["hallucination_detected"])
    passed_count = sum(1 for r in ok_results if r["judge"]["quality_gate_status"] == "PASS")
    regen_count = sum(1 for r in ok_results if r["summary_output"]["regeneration_attempts"] > 0)

    metrics: dict[str, Any] = {
        "evaluation_date": str(date.today()),
        "mock_mode": is_mock_batch,
        "data_warning": (
            "MOCK DEVELOPMENT RESULTS ONLY — NOT real model predictions or live Gemini API scores."
            if is_mock_batch
            else "Live execution results (automated screening is NOT clinical validation)."
        ),
        "total_attempted": len(batch),
        "successfully_generated": len(ok_results),
        "failed_requests": failed_count,
        "avg_accuracy": _avg(lambda r: r["judge"]["accuracy"]),
        "avg_completeness": _avg(lambda r: r["judge"]["completeness"]),
        "avg_no_invented_findings": _avg(lambda r: r["judge"]["no_invented_findings"]),
        "avg_clarity": _avg(lambda r: r["judge"]["clarity"]),
        "avg_cautious_wording": _avg(lambda r: r["judge"]["cautious_wording"]),
        "avg_total_score": _avg(lambda r: r["judge"]["total_score"]),
        "quality_gate_pass_rate": round(passed_count / len(ok_results), 4) if ok_results else None,
        "detected_hallucination_rate": round(hallucinated_count / len(ok_results), 4) if ok_results else None,
        "verified_hallucination_rate": None,  # Requires completed manual human evaluation
        "regeneration_rate": round(regen_count / len(ok_results), 4) if ok_results else None,
        "avg_generation_time_ms": _avg(lambda r: r["summary_output"]["generation_time_ms"]),
        "avg_evaluation_time_ms": _avg(lambda r: r["judge"]["evaluation_time_ms"]),
        "human_judge_agreement": "PENDING_HUMAN_EVALUATION",
    }

    if write_outputs:
        payload = {"mock": is_mock_batch, "metrics": metrics, "results": results}
        save_json(payload, SUMMARY_SCORES_JSON)
        save_json(metrics, EVAL_METRICS_JSON)

        csv_rows = []
        for r in results:
            if r["status"] == "ok":
                csv_rows.append(
                    {
                        "image_id": r["image_id"],
                        "status": "ok",
                        "mock": r["mock"],
                        "predicted_class": r["summary_output"]["predicted_class"],
                        "flagged": r["summary_output"]["flagged"],
                        "blocked": r["summary_output"]["blocked"],
                        "regeneration_attempts": r["summary_output"]["regeneration_attempts"],
                        "hallucination_detected": r["hallucination_report"]["hallucination_detected"],
                        "accuracy": r["judge"]["accuracy"],
                        "completeness": r["judge"]["completeness"],
                        "no_invented_findings": r["judge"]["no_invented_findings"],
                        "clarity": r["judge"]["clarity"],
                        "cautious_wording": r["judge"]["cautious_wording"],
                        "total_score": r["judge"]["total_score"],
                        "percentage": r["judge"]["percentage"],
                        "quality_gate_status": r["judge"]["quality_gate_status"],
                        "summary": r["summary_output"]["summary"],
                    }
                )
            else:
                csv_rows.append(
                    {
                        "image_id": r["image_id"],
                        "status": "failed",
                        "mock": r["mock"],
                        "summary": f"ERROR: {r['error_type']}: {r['error_message']}",
                    }
                )
        pd.DataFrame(csv_rows).to_csv(SUMMARY_RESULTS_CSV, index=False)
        charts = _generate_charts(results, is_mock_batch)
        _write_reports(metrics, results, charts)

    return {"metrics": metrics, "results": results}


def _write_reports(metrics: dict[str, Any], results: list[dict[str, Any]], charts: list[str]) -> None:
    banner = (
        "> **WARNING — MOCK DEVELOPMENT RUN:** These numbers were produced using **mock predictions and "
        "deterministic mock generation/judging** (`MOCK_MODE=true`). They are **NOT** real model predictions, "
        "live Gemini API evaluations, or clinical metrics.\n"
        if metrics["mock_mode"]
        else "> **Note:** Automated quality screening is not clinical validation. Human radiologist review remains mandatory.\n"
    )

    lines = [
        "# NeuroAssist AI — Summary Evaluation Report (Member 3)",
        "",
        f"**Date:** {metrics['evaluation_date']}  ",
        f"**Mock Mode:** `{metrics['mock_mode']}`",
        "",
        banner,
        "## Metrics Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total attempted | {metrics['total_attempted']} |",
        f"| Successfully generated | {metrics['successfully_generated']} |",
        f"| Failed API requests | {metrics['failed_requests']} |",
        f"| Average accuracy (0–5) | {metrics['avg_accuracy']} |",
        f"| Average completeness (0–5) | {metrics['avg_completeness']} |",
        f"| Average no invented findings (0–5) | {metrics['avg_no_invented_findings']} |",
        f"| Average clarity (0–5) | {metrics['avg_clarity']} |",
        f"| Average cautious wording (0–5) | {metrics['avg_cautious_wording']} |",
        f"| Average total score (0–25) | {metrics['avg_total_score']} |",
        f"| Automated quality gate pass rate | {metrics['quality_gate_pass_rate']} |",
        f"| Detected hallucination rate | {metrics['detected_hallucination_rate']} |",
        f"| Verified hallucination rate (human) | {metrics['verified_hallucination_rate']} (pending human review) |",
        f"| Regeneration rate | {metrics['regeneration_rate']} |",
        f"| Human–LLM judge agreement | {metrics['human_judge_agreement']} |",
        f"| Avg generation time (ms) | {metrics['avg_generation_time_ms']} |",
        f"| Avg evaluation time (ms) | {metrics['avg_evaluation_time_ms']} |",
        "",
        "## Generated Charts",
        "",
    ]
    for c in charts:
        lines.append(f"- `{Path(c).name}`")
    lines.append("")
    SUMMARY_EVAL_MD.write_text("\n".join(lines), encoding="utf-8")

    # Hallucination report
    h_lines = [
        "# NeuroAssist AI — Hallucination Detection Report (Member 3)",
        "",
        f"**Date:** {metrics['evaluation_date']} | **Mock Mode:** `{metrics['mock_mode']}`",
        "",
        banner,
        "Automated checks scan 11 unsupported-claim categories: `tumor_size`, `tumor_location`, "
        "`tumor_stage`, `tumor_grade`, `patient_symptoms`, `patient_medical_history`, `brain_swelling`, "
        "`bleeding`, `treatment_recommendations`, `survival_predictions`, and `confirmed_diagnosis`.",
        "",
        "> **Limitation:** Automated checks cannot guarantee detection of every possible hallucination. "
        "Detected hallucination rate is distinct from human-verified hallucination rate.",
        "",
        "| Image ID | Detected | Severity | Categories | Action |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in results:
        if r["status"] == "ok":
            hr = r["hallucination_report"]
            h_lines.append(
                f"| {r['image_id']} | {hr['hallucination_detected']} | {hr['severity']} | "
                f"{', '.join(hr['categories_triggered']) or 'none'} | {hr['recommended_action']} |"
            )
    h_lines.append("")
    HALLUCINATION_REPORT_MD.write_text("\n".join(h_lines), encoding="utf-8")


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run NeuroAssist AI batch summary evaluation pipeline.")
    parser.add_argument("--input", default=str(MOCK_PREDICTIONS_PATH), help="Path to JSON predictions file.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of predictions to evaluate.")
    parser.add_argument("--no-cache", action="store_true", default=False)
    args = parser.parse_args()

    raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
    preds = raw["valid_examples"] if isinstance(raw, dict) and "valid_examples" in raw else raw
    out = run_batch_evaluation(preds, limit=args.limit, use_cache=not args.no_cache)
    print(json.dumps(out["metrics"], indent=2))


if __name__ == "__main__":
    _cli()
