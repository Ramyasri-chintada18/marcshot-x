# Hallucination & Factual Consistency Report — NeuroAssist AI

**Report Date:** 2026-12-24

## 1. Deterministic Verification Layers Active
Integrated directly into `ExaminationService.evaluate_summary_for_exam()`:
- `generative_ai/factual_checks.py` (`check_factual_consistency`):
  - Verifies predicted class matches model output (and catches wrong primary class claims)
  - Verifies abnormality flag consistency against threshold
  - Verifies reported percentages/decimal scores match input scores (±1.5% / ±0.015)
  - Rejects physical measurements (cm/mm/cc), confirmed diagnosis claims, treatment/prognosis wording, guaranteed-normal claims, and missing radiologist disclaimer
- `generative_ai/hallucination_detector.py` (`detect_hallucinations`):
  - Scans 11 categories: `tumor_size`, `tumor_location`, `tumor_stage`, `tumor_grade`, `patient_symptoms`, `patient_medical_history`, `brain_swelling`, `bleeding`, `treatment_recommendations`, `survival_predictions`, `confirmed_diagnosis`

## 2. Quality Gate Override Behavior
- Any critical factual error or hallucination warning **overrides** a high numeric LLM judge score.
- Failing drafts trigger up to `2` automatic revision attempts with explicit feedback, then route to `AWAITING_RADIOLOGIST_REVIEW` with an explicit warning.

## 3. Verified Test Coverage
- `backend/tests/test_summary.py::test_deterministic_factual_checks_catch_hallucinated_score`: **PASSED**
- `backend/tests/test_ai_pipeline.py::test_auto_revision_max_two_attempts_and_programmatic_score`: **PASSED**
- Live Groq LLM hallucination audit count: **`0`** (blocked pending `groq` SDK, `GROQ_API_KEY`, and trained weights).
