# Groq Integration Report — NeuroAssist AI

**Report Date:** 2026-12-24  
**Research Prototype Notice:** NeuroAssist AI is a research prototype only, not a clinically validated diagnostic system.

## 1. Configuration Summary
- **Provider:** `groq`
- **Configured Summary Generator Model (LLM 1):** `openai/gpt-oss-120b`
- **Configured Independent LLM Judge Model (LLM 2):** `openai/gpt-oss-20b`
- **Distinct Model Enforcement:** Implemented and verified (`validate_distinct_models()` in `generative_ai/llm_config.py` and `ExaminationService.validate_distinct_groq_models()` in `backend/services/examination_service.py`). Silently reusing the same model is explicitly forbidden.
- **Privacy Guarantee:** Only anonymized structured prediction fields (`examination_ref`, model name/version, class scores, abnormality flag, threshold, limitations) are sent to Groq — never raw MRI images, patient names, emails, or phone numbers.

## 2. Live Connectivity Check Result (`generative_ai/test_llm_connections.py`)
- **Overall Status:** **`BLOCKED`**
- **Distinct models configured:** `true` (`openai/gpt-oss-120b` vs `openai/gpt-oss-20b`)
- **Groq SDK installed in `.venv`:** **`false`** (`groq` package not installed locally)
- **`GROQ_API_KEY` / `LLM_API_KEY` configured in local `backend/.env` or root `.env`:** **`false`**
- **Live generator API call:** Not executed (blocked by missing SDK & API key)
- **Live judge API call:** Not executed (blocked by missing SDK & API key)
- **Mock Mode Status:** `MOCK_MODE=true` (preserved honestly; real mode refuses mock predictions and never falls back to simulated text).

## 3. Root Causes Found
1. Legacy `backend/.env` lacked `GROQ_API_KEY` / `LLM_API_KEY` and kept `MOCK_MODE=true`.
2. Legacy `generative_ai/llm_config.py` silently defaulted `LLM_JUDGE_MODEL` to `generator_model` and did not read `backend/.env`.
3. `generative_ai/utils/retry_handler.py` required `tenacity` unconditionally (fixed with stdlib exponential backoff fallback).
4. `ml_model/weights/brain_mri_model.pth` is `0` bytes, blocking real model predictions upstream of the Groq generator.

## 4. Files Updated
- `generative_ai/llm_config.py`, `generative_ai/config.py`, `generative_ai/utils/retry_handler.py`, `generative_ai/test_llm_connections.py`
- `backend/config.py`, `backend/services/summary_service.py`, `backend/services/examination_service.py`, `backend/routes/examination_routes.py`
- `.env.example` (safe placeholder variables added; no secrets printed or committed)

## 5. Steps to Activate Live Groq Calls
1. Install `groq` (and `torch`/`torchvision` for real inference) inside `.venv`.
2. Provide a valid `GROQ_API_KEY` locally in `backend/.env` (never commit `.env`), with `LLM_PROVIDER=groq`, `LLM_GENERATOR_MODEL=openai/gpt-oss-120b`, `LLM_JUDGE_MODEL=openai/gpt-oss-20b`, and `MOCK_MODE=false`.
3. Run `.\.venv\Scripts\python.exe generative_ai\test_llm_connections.py` to confirm live availability of both distinct models on your Groq account.
