# NeuroAssist AI – Backend (Member 4)

Research-prototype FastAPI backend for **NeuroAssist AI – Brain MRI Review Assistant**. Handles dataset browsing, deep learning inference integration, Grad-CAM attention visualization, preliminary AI summary generation, LLM-as-Judge evaluation, held-out model evaluation reporting, SQLite persistence, and radiologist review workflows.

> **Important Disclaimer:** This backend is a research prototype only. It does **not** provide definitive medical diagnoses or treatment recommendations. All AI outputs require mandatory radiologist verification.

## Technology Stack

- **API:** FastAPI, Uvicorn, Pydantic v2, Pydantic Settings
- **ML & Imaging:** PyTorch, Torchvision, OpenCV, Pillow, NumPy, Pandas, Scikit-learn, Matplotlib
- **Database:** SQLAlchemy 2.x, SQLite (`PRAGMA foreign_keys=ON`)
- **Generative AI:** Google Gen AI SDK (`google-genai`)
- **Testing:** Pytest, HTTPX (`TestClient`)

## Folder Structure

```text
backend/
├── __init__.py
├── main.py                 # FastAPI app, lifespan, CORS, error handling, /api/v1/health
├── config.py               # Environment settings & project-root path resolution
├── schemas.py              # Pydantic request/response contracts
├── routes/
│   ├── __init__.py         # Shared dependencies & ORM serializers
│   ├── image_routes.py     # Dataset listing, image serving, dataset stats
│   ├── prediction_routes.py# Predict, analyze pipeline, analyses history, heatmaps
│   ├── summary_routes.py   # Summary generation, retrieval, LLM-as-Judge evaluation
│   ├── evaluation_routes.py# Held-out model metrics, confusion matrix, summary scores
│   ├── review_routes.py    # Radiologist review actions & history
│   └── dashboard_routes.py # Live aggregated dashboard metrics
├── services/
│   ├── __init__.py
│   ├── image_service.py    # Manifest reader & safe dataset path handling
│   ├── model_service.py    # PyTorch model loader & inference wrapper
│   ├── gradcam_service.py  # Grad-CAM integration & PNG serving
│   ├── summary_service.py  # Text-only LLM summary + judge + factual checks
│   ├── evaluation_service.py# Reads real evaluation/results/ artifacts
│   └── review_service.py   # Human review workflow preserving original AI summaries
├── database/
│   ├── __init__.py
│   ├── connection.py       # SQLAlchemy engine, SessionLocal, init_db
│   ├── models.py           # 5 ORM tables with relationships & mock flags
│   └── crud.py             # Reusable queries & dashboard aggregations
├── utils/
│   ├── __init__.py
│   ├── validators.py       # ID, split, review status & path-traversal checks
│   ├── exceptions.py       # Domain exceptions -> HTTP status codes
│   └── response_handler.py # Structured JSON logging & error payloads
├── tests/
│   ├── conftest.py         # Isolated SQLite DB & synthetic test dataset fixtures
│   ├── test_health.py
│   ├── test_images.py
│   ├── test_prediction.py
│   ├── test_summary.py
│   ├── test_evaluation.py
│   └── test_review.py
├── postman_collection.json # Manual API testing collection (all 20 endpoints)
├── .env.example
├── requirements.txt
└── README.md
```

## Windows Installation & Setup

Run from the repository root (`marcshot-x/`):

```powershell
# 1. Verify Python 3.12+
py -3.12 --version

# 2. Create and activate a virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install backend dependencies
python -m pip install --upgrade pip
pip install -r backend\requirements.txt

# 4. Copy environment configuration
Copy-Item backend\.env.example backend\.env
```

> Keep real credentials (`GEMINI_API_KEY`) strictly inside your local `backend/.env` file, which is excluded by `.gitignore`.

## Database Setup

SQLite tables are initialized automatically on FastAPI startup (`init_db()` in `backend/main.py`) with foreign-key enforcement enabled.

Tables created:
- `mri_images`
- `analysis_results`
- `ai_summaries`
- `summary_evaluations`
- `human_reviews`

Mock records generated under `MOCK_MODE=true` carry `is_mock=True` so real evaluation and dashboard endpoints (`include_mock=false` by default) remain unpolluted.

## Running the Backend

From the repository root:

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive documentation:
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`
- Health check: `http://127.0.0.1:8000/api/v1/health`

## API Overview (`/api/v1`)

See [documentation/api_documentation.md](../documentation/api_documentation.md) for full request/response contracts for Member 5.

## AI Module Integration Contracts

When other team members finalize their modules, the backend dynamically detects and integrates them without requiring backend rewrites:

1. **Member 1 (`data_pipeline/` & `dataset/`):**
   - Populates `dataset/splits/{train,validation,test}.csv` (columns: `filepath`, `label`, optional `image_id`, `split`) or `reports/dataset_manifest.csv`.
   - Optional `data_pipeline.preprocessing.preprocess_image(pil_image) -> torch.Tensor`.
2. **Member 2 (`ml_model/`):**
   - Saves trained weights to `ml_model/weights/brain_mri_model.pth`.
   - Exposes `build_resnet(num_classes=4)` or `create_model(num_classes=4)` in `ml_model/models/resnet.py` (or `cnn.py`).
   - Optional `ml_model.flagging.flag_prediction(tumor_score, class_scores, threshold) -> bool`.
   - Optional `ml_model.gradcam.generate_gradcam(model, image_path, output_path, target_class, device)`.
   - Validation-selected threshold should be placed in `configs/model_config.json` as `"flagging_threshold"`.
3. **Member 3 (`generative_ai/`):**
   - Optional `generative_ai.summary_generator.generate_summary(prediction_payload: dict)`.
   - Optional `generative_ai.llm_judge.evaluate_summary(summary: str, prediction: dict) -> dict`.
   - Optional `generative_ai.factual_checks.check_factual_consistency(summary: str, prediction: dict) -> dict`.
   - No raw MRI images are transmitted to external LLM services.

When ready to run real inference, set `MOCK_MODE=false` in `backend/.env`. Missing model weights strictly return `503 Service Unavailable`—the server never silently falls back to mock predictions.

## Independent Held-Out Model Evaluation

Once Member 1 and Member 2 deliver `dataset/splits/test.csv` and `ml_model/weights/brain_mri_model.pth`:

```powershell
python -m evaluation.test_model
```

This writes actual metrics and confusion matrix plots to `evaluation/results/` without tuning the model or threshold on test data.

## Running Automated Tests

```powershell
pytest backend\tests -v
```

Tests run against isolated temporary SQLite databases and synthetic temporary images without requiring external API keys or modifying project data.

## Frontend Integration (Member 5)

- Allowed default CORS origin: `http://localhost:5173`
- Base API URL: `http://127.0.0.1:8000/api/v1`
- Check `mock: true/false` on predictions, summaries, and evaluations to display a clear development badge when `MOCK_MODE=true`.

## Troubleshooting

- **503 `model_unavailable`:** Expected when `MOCK_MODE=false` and `ml_model/weights/brain_mri_model.pth` is missing or empty.
- **Empty image listing (`total: 0`):** Extract `Mars-Shot-X-Dataset--main.zip` and generate manifests via Member 1's pipeline.
- **404 on `/evaluation/confusion-matrix`:** Run `python -m evaluation.test_model` after dataset and weights are ready.
- **Missing `google-genai` or `torchvision`:** Install via `pip install -r backend\requirements.txt`.

## Known Limitations

- The dataset contains individual brain MRI images without patient-level identifiers; split-level leakage cannot be ruled out.
- Radiologist review actions are demonstration functionality with **no production authentication or authorization**.
- LLM-as-Judge scores are automated quality checks, not clinical validation.
- Grad-CAM overlays show model attention only, not confirmed tumor boundaries.
- Not a clinically validated medical device.
