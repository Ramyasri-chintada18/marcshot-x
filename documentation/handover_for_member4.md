# Final Handover Guide — For Member 4 (FastAPI Backend)

This handover consolidates the exact integration contract exposed by **Members 1, 2, and 3**.  
Importing any Member 2 or Member 3 module **never** triggers model training, batch evaluation, or API calls at import time.  
`backend/` and `frontend/` are untouched and `dataset/splits/test.csv` (`819` images) is strictly preserved for Member 4's independent final evaluation.

---

## 1. Reusable Python Functions

### Member 2 — Deep Learning, Flagging & Grad-CAM
```python
from ml_model.predict import load_model, predict_image, validate_and_load_image
from ml_model.flagging import calculate_tumor_score, flag_abnormality, get_flag_label
from ml_model.gradcam import generate_gradcam
```
- `load_model(weights_path=None, device="auto") -> dict` — call **once** at FastAPI startup.
- `predict_image(image_path, image_id=None, bundle=None, threshold=None, weights_path=None, device="auto") -> dict`
- `calculate_tumor_score(class_scores, tumor_keys=None) -> float`
- `flag_abnormality(tumor_score, threshold=0.5) -> bool`
- `generate_gradcam(image_path, output_path=None, bundle=None, weights_path=None, device="auto", target_class=None, alpha=0.42) -> dict`

### Member 3 — Generative AI Summary, Safety & LLM-as-Judge
```python
from generative_ai.summary_generator import generate_summary
from generative_ai.factual_checks import check_factual_consistency
from generative_ai.hallucination_detector import detect_hallucinations
from generative_ai.llm_judge import evaluate_summary
from generative_ai.evaluation_pipeline import run_summary_evaluation
```
- `generate_summary(prediction_data, settings=None, client=None, max_regenerations=1) -> dict`
- `check_factual_consistency(prediction_data, summary) -> dict`
- `detect_hallucinations(prediction_data, summary, use_llm=None, settings=None, client=None) -> dict`
- `evaluate_summary(prediction_data, summary, rubric=None, settings=None, client=None) -> dict`
- `run_summary_evaluation(prediction_data, settings=None, client=None, use_llm_hallucination_audit=None) -> dict`

---

## 2. Required Environment Variables (`.env`, git-ignored)

```env
MODEL_WEIGHTS_PATH=ml_model/weights/brain_mri_model.pth
LLM_PROVIDER=groq
LLM_API_KEY=<your_groq_api_key>
LLM_MODEL=openai/gpt-oss-120b
MOCK_MODE=false
LLM_TEMPERATURE=0.1
LLM_TIMEOUT=60
LLM_MAX_RETRIES=3
```
*(Alternative: set `GEMINI_API_KEY`, `GEMINI_MODEL`, and `LLM_PROVIDER=gemini`.)*

---

## 3. Required Trained Artifacts (Before Real Inference)

- `ml_model/weights/brain_mri_model.pth` *(currently pending Colab/Kaggle training export)*
- `configs/class_mapping.json` *(present: `0=glioma, 1=meningioma, 2=notumor, 3=pituitary`)*
- `configs/preprocessing_config.json` *(present: `224×224×3`, letterbox, ImageNet norm)*
- `configs/model_config.json` *(present; threshold/metrics populated after training)*

---

## 4. Error Handling Contract

| Error | HTTP Mapping Suggestion | Meaning |
| --- | ---: | --- |
| `FileNotFoundError` | `404` / `503` | Missing MRI file or missing `brain_mri_model.pth` weights |
| `ValueError` | `400` | Corrupt/unsupported MRI image |
| `pydantic.ValidationError` | `422` | Inconsistent prediction payload sent to Member 3 |
| `LLMConfigurationError` | `503` | Missing API key or model ID when `MOCK_MODE=false` |
| `LLMAPIError` | `502` | Groq/Gemini request failed after bounded retries (never falls back to mock) |

---

## 5. Schemas & Verified Status

- **Actual prediction response examples:** *Pending extraction of `NeuroAssist_Member2_Results.zip` (`outputs/predictions/validation_predictions.json`).*
- **Actual generated summary response examples:** *Pending real validation predictions (Groq `openai/gpt-oss-120b` is live-verified on mock contract fixture `MOCK_MRI_001` only).*
- See [model_integration.md](model_integration.md) and [generative_ai_integration.md](generative_ai_integration.md) for full schema tables and FastAPI router examples.
