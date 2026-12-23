# NeuroAssist AI – API Documentation (v1)

Base URL: `http://127.0.0.1:8000/api/v1`  
Frontend CORS Origin: `http://localhost:5173`  
Interactive Swagger Docs: `http://127.0.0.1:8000/docs`

> All example scores below illustrate the **JSON response format only**, not actual model results. In development mode (`MOCK_MODE=true`), responses include `"mock": true`.

---

## Standard Error Format

```json
{
  "error": {
    "code": "model_unavailable",
    "message": "Trained model weights not found or empty.",
    "details": {},
    "request_id": "a1b2c3d4e5f6"
  }
}
```

---

## 1. Health

### `GET /api/v1/health`
Returns server, database, and AI module readiness.

```json
{
  "status": "healthy",
  "app_name": "NeuroAssist AI",
  "version": "1.0.0",
  "environment": "development",
  "mock_mode": true,
  "database": { "available": true, "detail": "SQLite connection healthy." },
  "model": { "available": false, "detail": "Development MOCK_MODE is enabled." },
  "gradcam": { "available": false, "detail": "Development MOCK_MODE enabled." },
  "summary_generator": { "available": false, "detail": "Development MOCK_MODE enabled." },
  "llm_judge": { "available": false, "detail": "Development MOCK_MODE enabled." },
  "disclaimer": "AI prediction requires radiologist verification. Research prototype only; not a definitive medical diagnosis."
}
```

---

## 2. Images & Dataset (No Ground-Truth Labels Exposed)

### `GET /api/v1/images?dataset_split=test&page=1&page_size=20`
Lists available MRI images with pagination and optional split filter (`train`, `validation`, `test`).

### `GET /api/v1/images/{image_id}`
Returns image metadata (`image_id`, `filename`, `dataset_split`, `file_url`, `created_at`).

### `GET /api/v1/images/{image_id}/file`
Returns the MRI image binary file (`image/png`, `image/jpeg`, etc.).

### `GET /api/v1/dataset/statistics`
Returns aggregate counts per split, `dataset_ready`, and the patient-identifier limitation notice.

---

## 3. Predictions & Complete Analysis Pipeline

### `POST /api/v1/predict`
Request:
```json
{
  "image_id": "MRI_001"
}
```
Response (`200 OK`, illustrative format):
```json
{
  "analysis_id": "ANL_1A2B3C4D5E6F",
  "image_id": "MRI_001",
  "predicted_class": "glioma",
  "prediction_score": 0.92,
  "tumor_score": 0.99,
  "flagged": true,
  "class_scores": {
    "glioma": 0.92,
    "meningioma": 0.04,
    "notumor": 0.01,
    "pituitary": 0.03
  },
  "flagging_threshold": 0.5,
  "model_version": "MOCK-DEV-ONLY",
  "inference_time_ms": 1.24,
  "heatmap_url": null,
  "heatmap_disclaimer": null,
  "review_status": "pending",
  "disclaimer": "AI prediction requires radiologist verification. Research prototype only; not a definitive medical diagnosis.",
  "mock": true,
  "created_at": "2026-12-23T06:00:00Z"
}
```
When `MOCK_MODE=false` and model weights are missing, returns `503 Service Unavailable`.

### `POST /api/v1/analyze`
Request:
```json
{
  "image_id": "MRI_001",
  "include_heatmap": true,
  "include_summary": true,
  "include_evaluation": true
}
```
Runs prediction, optional Grad-CAM heatmap generation, optional preliminary summary generation, and optional LLM-as-Judge evaluation. Returns `201 Created` with `analysis`, `summary`, `evaluation`, `reviews`, `stage_failures`, and `mock`.

### `GET /api/v1/analyses?flagged=true&review_status=pending&include_mock=true&page=1&page_size=20`
Lists stored analyses with filtering and pagination.

### `GET /api/v1/analyses/{analysis_id}`
Returns complete analysis details including latest summary, evaluation, and review history.

### `GET /api/v1/heatmaps/{analysis_id}`
Returns the Grad-CAM attention visualization PNG (`image/png`).

---

## 4. Summaries & LLM-as-Judge

### `POST /api/v1/summaries/generate`
Request:
```json
{ "analysis_id": "ANL_1A2B3C4D5E6F" }
```
Returns `201 Created` with `summary_id`, `analysis_id`, `generated_summary`, `model_name`, `disclaimer`, `mock`, and `created_at`.

### `GET /api/v1/summaries/{summary_id}`
Returns a stored summary by ID.

### `POST /api/v1/summaries/evaluate`
Request:
```json
{ "summary_id": "SUM_1A2B3C4D5E6F" }
```
Response (`201 Created`, illustrative format):
```json
{
  "evaluation_id": "EVAL_1A2B3C4D5E6F",
  "summary_id": "SUM_1A2B3C4D5E6F",
  "accuracy": 5,
  "completeness": 4,
  "no_invented_findings": 5,
  "clarity": 5,
  "cautious_wording": 5,
  "total_score": 24,
  "max_score": 25,
  "unsupported_claims": [],
  "manual_review_required": true,
  "factual_checks": {
    "mentions_predicted_class": true,
    "mentions_radiologist_verification": true,
    "passed_deterministic_checks": true
  },
  "evaluator": "MOCK-LLM-JUDGE",
  "disclaimer": "LLM-as-Judge scores are automated quality checks only and do not constitute proof of clinical correctness. Human review is required.",
  "mock": true,
  "created_at": "2026-12-23T06:00:05Z"
}
```

---

## 5. Evaluation

### `GET /api/v1/evaluation/model`
Returns actual held-out test metrics from `evaluation/results/`. Returns `"available": false` if real evaluation artifacts have not yet been generated.

### `GET /api/v1/evaluation/confusion-matrix`
Returns the generated confusion matrix PNG plot (`404` if not yet generated).

### `GET /api/v1/evaluation/summaries?include_mock=false`
Returns average rubric scores and recent evaluations (excludes mock records by default).

---

## 6. Radiologist Reviews (Prototype – No Auth)

### `POST /api/v1/reviews`
Request:
```json
{
  "analysis_id": "ANL_1A2B3C4D5E6F",
  "review_status": "corrected",
  "corrected_summary": "Radiologist-edited preliminary observation pending verification.",
  "reviewer_comments": "Tightened wording."
}
```
Allowed `review_status` values: `accepted`, `rejected`, `corrected`. (`corrected_summary` is required when status is `corrected`; `original_summary` is always preserved.)

### `GET /api/v1/reviews?analysis_id=...&review_status=...&page=1&page_size=20`
Lists human review records ordered newest first.

### `GET /api/v1/reviews/{review_id}`
Retrieves a single human review record.

---

## 7. Dashboard

### `GET /api/v1/dashboard/statistics?include_mock=false`
Returns live totals (dataset images, analyzed, flagged/unflagged, review counts), prediction distribution, real model evaluation metrics (when available), average summary scores, and the 10 most recent analyses.
