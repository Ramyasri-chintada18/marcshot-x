# Backend Model Integration Report — NeuroAssist AI

**Report Date:** 2026-12-24  
**Research Prototype Notice:** NeuroAssist AI is a research prototype only, not a clinically validated diagnostic system.

## 1. Current Backend Model Status
- **Checkpoint path:** `ml_model/weights/brain_mri_model.pth` (`0` bytes — empty placeholder)
- **Model loaded:** `false`
- **Inference available:** `false`
- **Grad-CAM available:** `false`
- **Dataset images on disk:** `0 / 5,460` (`dataset_available: false`)
- **Mock mode:** `true` (preserved honestly until trained weights and `GROQ_API_KEY` are supplied)
- **Real-mode safeguard:** When `MOCK_MODE=false` and weights are missing/invalid, `ModelService.predict_image()` and `ExaminationService.run_full_analysis()` strictly return `MODEL_UNAVAILABLE` (HTTP `503`) with zero mock fallback.

## 2. Health Endpoint Verification (`GET /api/v1/health`)
Updated to report real runtime readiness instead of import-only status:
- `dataset_available` (scans `dataset/` for actual image files)
- `checkpoint_available` (checks non-empty `brain_mri_model.pth`)
- `model_loaded`, `selected_model`, `model_version`, `inference_available`, `gradcam_available`
- `summary_generator.available` & `llm_judge.available` (require both `groq` SDK + API key + distinct model IDs, or configured Gemini credentials)
- `mock_mode`

## 3. Blockers Preventing Real Backend Inference
1. Missing non-empty trained `.pth` checkpoint at `ml_model/weights/brain_mri_model.pth`.
2. Missing `torch` and `torchvision` in `.venv`.
3. Missing MRI image files in `dataset/processed/` (`0 / 5,460`).
4. Missing `groq` SDK and `GROQ_API_KEY` in local `backend/.env`.
