"""Unit & integration tests for the dual-model Groq AI pipeline & mock remediation.

NOTE: These tests exercise code paths using local SQLite test DBs and monkeypatched
LLM responses; they do NOT constitute live Groq API verification or real model
inference results.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from backend.config import Settings
from backend.database.connection import Base, build_engine, init_db
from backend.database.models import AISummary, AnalysisResult, HumanReview, MRIImage, PublishedReport, SummaryEvaluation
from backend.services.examination_service import (
    ExaminationService,
    GeneratedSummaryJSON,
    IndependentJudgeJSON,
    flag_mock_approved_reports,
)
from backend.utils.exceptions import ExternalServiceError, InvalidInputError
from generative_ai.llm_config import LLMConfigurationError, LLMSettings, validate_distinct_models


def _make_session():
    engine = build_engine("sqlite:///:memory:")
    init_db(engine)
    from sqlalchemy.orm import sessionmaker

    return sessionmaker(bind=engine, expire_on_commit=False)()


def test_distinct_models_enforcement():
    same = LLMSettings(
        api_key="gsk_fake",
        generator_model="openai/gpt-oss-120b",
        judge_model="openai/gpt-oss-120b",
        mock_mode=False,
        temperature=0.1,
        timeout_sec=30.0,
        max_retries=1,
        provider="groq",
    )
    with pytest.raises(LLMConfigurationError):
        validate_distinct_models(same)

    svc = ExaminationService(
        settings=Settings(
            llm_generator_model="openai/gpt-oss-120b",
            llm_judge_model="openai/gpt-oss-120b",
            groq_model="openai/gpt-oss-120b",
        )
    )
    with pytest.raises(ExternalServiceError) as exc:
        svc.validate_distinct_groq_models()
    assert exc.value.error_code == "llm_same_model_forbidden"


def test_flag_mock_approved_reports_preserves_history_and_deactivates_publication():
    db = _make_session()
    db.add(MRIImage(image_id="IMG_MOCK_1", image_path="outputs/patient_uploads/x.png", dataset_split="patient_upload"))
    db.flush()
    db.add(
        AnalysisResult(
            analysis_id="ANL_MOCK_1",
            image_id="IMG_MOCK_1",
            predicted_class="meningioma",
            prediction_score=0.44,
            tumor_score=0.81,
            flagged=True,
            class_scores={"glioma": 0.2, "meningioma": 0.44, "notumor": 0.19, "pituitary": 0.17},
            model_version="MOCK-DEV-ONLY",
            inference_time=1.0,
            is_mock=True,
            review_status="accepted",
            workflow_status="REPORT_PUBLISHED",
        )
    )
    db.flush()
    db.add(
        AISummary(
            summary_id="SUM_MOCK_1",
            analysis_id="ANL_MOCK_1",
            generated_summary="[DEVELOPMENT MOCK OUTPUT — simulated]",
            model_name="MOCK-DEV-ONLY",
            is_mock=True,
        )
    )
    db.add(
        HumanReview(
            review_id="REV_MOCK_1",
            analysis_id="ANL_MOCK_1",
            review_status="accepted",
        )
    )
    db.add(
        PublishedReport(
            report_id="RPT_MOCK_1",
            analysis_id="ANL_MOCK_1",
            approved_report_content={"reviewed_findings": "old"},
            report_version=1,
            report_source="MOCK",
            provenance={"is_mock": True},
            is_active=True,
        )
    )
    db.commit()

    res = flag_mock_approved_reports(db)
    assert "ANL_MOCK_1" in res["flagged_analysis_ids"]
    assert "RPT_MOCK_1" in res["deactivated_published_reports"]

    rec = db.get(AnalysisResult, "ANL_MOCK_1")
    assert rec.review_status == "re_review_required"
    assert rec.workflow_status == "RE_REVIEW_REQUIRED"
    assert rec.re_review_required is True
    # Historical records preserved!
    assert db.get(HumanReview, "REV_MOCK_1") is not None
    assert db.get(AISummary, "SUM_MOCK_1") is not None
    # Active publication deactivated!
    assert db.get(PublishedReport, "RPT_MOCK_1").is_active is False


def test_real_generator_rejects_mock_prediction():
    db = _make_session()
    db.add(MRIImage(image_id="IMG_M2", image_path="outputs/x.png", dataset_split="patient_upload"))
    anl = AnalysisResult(
        analysis_id="ANL_M2",
        image_id="IMG_M2",
        predicted_class="glioma",
        prediction_score=0.6,
        tumor_score=0.7,
        flagged=True,
        class_scores={"glioma": 0.6, "meningioma": 0.05, "notumor": 0.3, "pituitary": 0.05},
        model_version="MOCK-DEV-ONLY",
        inference_time=1.0,
        is_mock=True,
    )
    db.add(anl)
    db.commit()

    svc = ExaminationService(settings=Settings(mock_mode=False))
    with pytest.raises(InvalidInputError):
        svc.generate_summary_for_exam(db, anl)


def test_auto_revision_max_two_attempts_and_programmatic_score(monkeypatch):
    db = _make_session()
    db.add(MRIImage(image_id="IMG_R1", image_path="outputs/r1.png", dataset_split="validation"))
    anl = AnalysisResult(
        analysis_id="ANL_R1",
        image_id="IMG_R1",
        predicted_class="notumor",
        prediction_score=0.88,
        tumor_score=0.12,
        flagged=False,
        class_scores={"glioma": 0.04, "meningioma": 0.04, "notumor": 0.88, "pituitary": 0.04},
        model_version="resnet18-v1",
        inference_time=45.0,
        is_mock=False,
    )
    db.add(anl)
    db.commit()

    svc = ExaminationService(
        settings=Settings(
            mock_mode=False,
            llm_generator_model="openai/gpt-oss-120b",
            llm_judge_model="openai/gpt-oss-20b",
        )
    )
    calls = {"gen": 0, "judge": 0}

    def fake_groq(*, model_id, system_prompt, user_prompt, temperature):
        if model_id == "openai/gpt-oss-120b":
            calls["gen"] += 1
            return (
                {
                    "preliminary_summary": (
                        "The model did not flag this examination under the 50% threshold. "
                        "Highest category: No Tumor (88%, tumor score 12%). "
                        "Preliminary research result only; radiologist verification is required."
                    ),
                    "predicted_class": "notumor",
                    "abnormality_flag": False,
                    "model_limitations": "2D research classifier only.",
                    "review_required": True,
                },
                f"req-gen-{calls['gen']}",
                12.5,
            )
        calls["judge"] += 1
        return (
            {
                "accuracy": 4,
                "completeness": 4,
                "no_invented_findings": 4,
                "clarity": 4,
                "cautious_wording": 4,  # total=20 -> REVISION_REQUIRED
                "unsupported_claims": [],
                "factual_errors": [],
                "evaluation_explanation": "Slightly concise; add uncertainty framing.",
                "recommended_action": "REVISION_REQUIRED",
            },
            f"req-jdg-{calls['judge']}",
            10.0,
        )

    monkeypatch.setattr(svc, "_call_groq_json", fake_groq)
    out = svc.revise_summary_if_needed(db, anl, max_revisions=2)
    assert out["revisions_done"] == 2
    assert calls["gen"] == 3  # initial + 2 auto revisions max
    assert calls["judge"] == 3
    assert out["evaluation"].total_score == 20
    assert out["evaluation"].judge_model == "openai/gpt-oss-20b"
    assert out["summary"].model_name == "openai/gpt-oss-120b"
    assert out["warning"] is not None
    assert anl.workflow_status == "AWAITING_RADIOLOGIST_REVIEW"
    all_summaries = db.scalars(select(AISummary).where(AISummary.analysis_id == "ANL_R1")).all()
    assert len(all_summaries) == 3
