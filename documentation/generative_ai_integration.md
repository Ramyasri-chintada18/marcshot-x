# Generative AI Integration Guide — For Member 4 (FastAPI Backend)

This document defines the reusable Python interface exposed by `generative_ai/` (Member 3).  
Importing these functions **never** triggers batch evaluation, model training, or API calls at import time.

---

## 1. Public Function Signatures

```python
from generative_ai.summary_generator import generate_summary
from generative_ai.llm_judge import evaluate_summary
from generative_ai.factual_checks import check_factual_consistency
from generative_ai.hallucination_detector import detect_hallucinations
from generative_ai.evaluation_pipeline import run_summary_evaluation
```

| Function | Signature | Purpose |
| --- | --- | --- |
| `generate_summary` | `(prediction_data, settings=None, client=None, max_regenerations=1) -> dict` | Validates input, routes prompt, generates summary, runs factual check, regenerates once if needed, blocks if still failing. |
| `check_factual_consistency` | `(prediction_data, summary) -> dict` | Deterministic checks (class, flagging, scores, image ID, measurements, diagnosis, treatments, guaranteed-normal, disclaimer). |
| `detect_hallucinations` | `(prediction_data, summary, use_llm=None, settings=None, client=None) -> dict` | 11-category deterministic scan + optional Gemini claim audit. |
| `evaluate_summary` | `(prediction_data, summary, rubric=None, settings=None, client=None) -> dict` | Independent 25-point LLM-as-Judge evaluation with programmatic totals & hard-fail overrides. |
| `run_summary_evaluation` | `(prediction_data, settings=None, client=None, use_llm_hallucination_audit=None) -> dict` | End-to-end helper returning summary, factual check, hallucination report, and judge result. |

---

## 2. FastAPI Example Integration

```python
from fastapi import APIRouter, HTTPException
from pydantic import ValidationError
from generative_ai.evaluation_pipeline import run_summary_evaluation
from generative_ai.llm_config import LLMAPIError, LLMConfigurationError

router = APIRouter()

@router.post("/summaries")
def create_summary(prediction_payload: dict):
    try:
        return run_summary_evaluation(prediction_payload)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors())
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except LLMAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
```

---

## 3. Input Schema (`PredictionInput`)

Required fields (never send ground-truth dataset labels or raw MRI images):
- `image_id` (`str`)
- `predicted_class` (`"glioma" | "meningioma" | "notumor" | "pituitary"`)
- `prediction_score` (`float`, `0..1`, matches top class score)
- `tumor_score` (`float`, `0..1`, equals `glioma + meningioma + pituitary`)
- `flagged` (`bool`, matches `tumor_score >= threshold`)
- `threshold` (`float`, `0..1`)
- `class_scores` (`dict[str, float]`, sums to `~1.0 ± 0.02`)
- `model_version` (`str`)

---

## 4. Safety & Error Semantics

- **`MOCK_MODE=true`**: Returns deterministic mock outputs clearly marked `"mock": true`.
- **`MOCK_MODE=false`**: Requires `GEMINI_API_KEY` and `GEMINI_MODEL` in project root `.env`. Failures raise `LLMConfigurationError` or `LLMAPIError` — **never** silently returning mock responses.
- **Blocked summaries**: When `summary_output["blocked"] == True`, do **not** display normally as passed; route to manual review (`review_status == "manual_review_required"`).
- **Mandatory human review**: `human_review_required` is always `True`.
