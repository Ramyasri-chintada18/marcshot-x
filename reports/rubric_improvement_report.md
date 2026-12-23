# Rubric Improvement Report — NeuroAssist AI (Member 3)

**Current Rubric Version:** `1.0` ([generative_ai/rubric.json](../generative_ai/rubric.json))  
**Status:** **PENDING HUMAN EVALUATION** (initial rubric baseline created; no human review scores exist yet)

---

## 1. Original Rubric (v1.0)

Five criteria × 5 marks = **25 marks total**:
1. **Accuracy (0–5):** Class, flagging status, threshold, and numerical scores match input.
2. **Completeness (0–5):** Covers class, score, flagging status, limitation, and radiologist review.
3. **No Invented Findings (0–5):** Zero unsupported clinical facts beyond model output.
4. **Clarity (0–5):** Concise (~40–80 words), readable, neutral tone.
5. **Cautious Wording (0–5):** Frames scores as model outputs (not calibrated probabilities), avoids diagnosis claims, notes limitations for unflagged scans, mandates radiologist verification.

**Initial Quality Gate Thresholds (engineering defaults, pending human calibration):**
- `22–25`: `PASS` automated quality screening
- `18–21`: `REVISE`
- `< 18`: `FAIL`
- **Hard-fail overrides** regardless of total score: unsupported medical finding, wrong predicted class, wrong flagging status, materially incorrect score, confirmed diagnosis claimed, or missing human review disclaimer.

---

## 2. Human vs LLM Judge Disagreements

> **Status:** `PENDING_HUMAN_EVALUATION` — `evaluation/manual_review.csv` has been generated with **empty** human score columns (plus 2 clearly labeled synthetic flawed negative controls). No human ratings or disagreement statistics are fabricated.

---

## 3. Planned Refinement Workflow

1. Independent reviewers score `evaluation/manual_review.csv` **before** viewing LLM judge scores.
2. Run `python -m generative_ai.judge_comparison` to populate `evaluation/results/judge_comparison.csv` (MAE, criterion-wise agreement, pass/fail agreement, Spearman correlation, weighted Cohen's kappa, hallucination P/R).
3. Inspect disagreement categories (`judge_too_lenient`, `judge_too_strict`, `judge_missed_hallucination`, false penalty on cautious wording).
4. Record updated rubric definitions in `generative_ai/rubric.json` (bump to `v1.1` / `v2.0`) using **validation/development** summaries only.
5. Freeze the final rubric **before** evaluating held-out test summaries with Member 4.
