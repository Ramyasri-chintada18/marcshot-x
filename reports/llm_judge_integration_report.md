# Independent LLM Judge Integration Report — NeuroAssist AI

**Report Date:** 2026-12-24  
**Research Prototype Notice:** Automated LLM-as-Judge scores are quality screening checks only, never proof of clinical correctness.

## 1. Architecture
- **Generator Model (LLM 1):** `openai/gpt-oss-120b`
- **Independent Judge Model (LLM 2):** `openai/gpt-oss-20b`
- **Separation Check:** Enforced in both `generative_ai/llm_config.py` and `backend/services/examination_service.py`; identical model IDs raise `LLMConfigurationError` / HTTP `503` (`llm_same_model_forbidden`).
- **Schema Validation:** Strict Pydantic v2 `IndependentJudgeJSON` (`accuracy`, `completeness`, `no_invented_findings`, `clarity`, `cautious_wording` integers `0..5`, `unsupported_claims`, `factual_errors`, `evaluation_explanation`, `recommended_action`).
- **Programmatic Scoring:** `total_score` (out of `25`) is **computed in Python**, never trusted from the LLM.
- **Quality Gate Rules:**
  - `22–25` + no critical factual failure + no hallucination warning → `READY_FOR_RADIOLOGIST_REVIEW`
  - `18–21` or factual failure → `REVISION_REQUIRED`
  - `0–17` or critical inconsistency → `REJECTED` (hard override)
- **Automatic Revision Loop:** Maximum `2` revision attempts (`MAX_AUTO_REVISIONS = 2`). Preserves all summary versions and routes unresolved drafts to manual radiologist review with an explicit warning.

## 2. Database Persistence (`summary_evaluations`)
Extended safely via additive SQLite migrations with:
`judge_provider`, `judge_model`, `evaluation_explanation`, `factual_errors`, `hallucination_warnings`, `quality_gate_status`.

## 3. Current Live Status
- **Code & Unit Tests:** Verified (`test_distinct_models_enforcement`, `test_auto_revision_max_two_attempts_and_programmatic_score` passed).
- **Live Groq Judge Execution:** **`BLOCKED`** — requires `groq` SDK and `GROQ_API_KEY` in local `backend/.env` plus real trained model weights upstream.
- **Human Calibration Evaluation (Section 20):** Not yet performed; no fabricated human scores are reported.
