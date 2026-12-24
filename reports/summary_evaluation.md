# Summary Evaluation Report — NeuroAssist AI

**Report Date:** 2026-12-24  
**Status:** **`NO LIVE LLM SUMMARIES EVALUATED YET — BLOCKED ON MISSING MODEL WEIGHTS & GROQ_API_KEY`**

## 1. Rubric Configuration
Uses `generative_ai/rubric.json` (`rubric_version: 1.0`, maximum score `25`):
- Accuracy (0–5)
- Completeness (0–5)
- No invented findings (0–5)
- Clarity (0–5)
- Cautious wording (0–5)

## 2. Actual Database Evaluation Counts (`neuroassist.db`)
- Real LLM summaries generated (`output_source='REAL_LLM'`): **`0`**
- Independent LLM Judge evaluations stored (`summary_evaluations`): **`0`**
- Legacy mock summaries present (`is_mock=1`, `model_name='MOCK-DEV-ONLY'`): **`2`** (`SUM_PAT_1_2F1C1F`, `SUM_PAT_2_2F0E11`)
- Mock-approved report remediated to `RE_REVIEW_REQUIRED`: **`1`** (`ANL_PAT_1_D593AA`)

## 3. Manual Human Evaluation Status (Section 20)
Human-reviewer vs. LLM-judge agreement metrics have **not been fabricated** and cannot be computed until live Groq summaries exist and human reviewers independently score a documented sample.
