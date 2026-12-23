# Model Integration Guide — For Member 4 (FastAPI Backend)

This document describes how Member 4 integrates Member 2's trained brain MRI classifier (`ml_model/`) into the FastAPI backend without triggering training or loading weights on every request.

---

## 1. Public Reusable Functions

Importing `ml_model.predict`, `ml_model.flagging`, or `ml_model.gradcam` **never** starts model training.

```python
from ml_model.predict import load_model, predict_image, validate_and_load_image
from ml_model.flagging import calculate_tumor_score, flag_abnormality, get_flag_label
from ml_model.gradcam import generate_gradcam
```

| Module & Function | Signature | Purpose |
| --- | --- | --- |
| `ml_model.predict.load_model` | `(weights_path=None, device="auto") -> dict[str, Any]` | Loads checkpoint, class mapping, preprocessing config, threshold, and model once at startup. |
| `ml_model.predict.validate_and_load_image` | `(image_path) -> PIL.Image.Image` | Validates existence, extension, readability, and converts to 3-channel grayscale-replicated RGB. |
| `ml_model.predict.predict_image` | `(image_path, image_id=None, bundle=None, threshold=None, weights_path=None, device="auto") -> dict[str, Any]` | Runs deterministic preprocessing, inference, softmax scoring, tumor score calculation, and flagging. |
| `ml_model.flagging.calculate_tumor_score` | `(class_scores, tumor_keys=None) -> float` | Computes `glioma + meningioma + pituitary` clamped to `[0.0, 1.0]`. |
| `ml_model.flagging.flag_abnormality` | `(tumor_score, threshold=0.5) -> bool` | Returns `True` if `tumor_score >= threshold`. |
| `ml_model.gradcam.generate_gradcam` | `(image_path, output_path=None, bundle=None, weights_path=None, device="auto", target_class=None, alpha=0.42) -> dict[str, Any]` | Generates 3-panel Grad-CAM visualization (original, heatmap, overlay) keeping gradients enabled. |

---

## 2. FastAPI Startup & Endpoint Pattern

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from ml_model.predict import load_model, predict_image
from ml_model.gradcam import generate_gradcam

ml_bundle = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global ml_bundle
    ml_bundle = load_model(weights_path="ml_model/weights/brain_mri_model.pth", device="auto")
    yield

app = FastAPI(lifespan=lifespan)

@app.post("/predict")
def predict_endpoint(image_path: str, image_id: str):
    try:
        return predict_image(image_path, image_id=image_id, bundle=ml_bundle)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@app.post("/gradcam")
def gradcam_endpoint(image_path: str, output_path: str):
    try:
        return generate_gradcam(image_path, output_path=output_path, bundle=ml_bundle)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
```

---

## 3. Prediction Output Schema (Compatible with Member 3 `PredictionInput`)

Real predictions from trained weights always set `"mock": false`:

```json
{
  "image_id": "MRI_001",
  "predicted_class": "glioma",
  "prediction_score": 0.92,
  "tumor_score": 0.99,
  "flagged": true,
  "flag_label": "Flagged for review",
  "threshold": 0.5,
  "class_scores": {
    "glioma": 0.92,
    "meningioma": 0.04,
    "notumor": 0.01,
    "pituitary": 0.03
  },
  "model_version": "1.0",
  "architecture": "resnet18",
  "review_status": "pending",
  "inference_time_ms": 14.2,
  "mock": false,
  "disclaimer": "AI prediction requires qualified radiologist verification. Research prototype only; not a confirmed medical diagnosis."
}
```
*(Values above are illustrative format examples only — actual predictions require trained `ml_model/weights/brain_mri_model.pth`.)*

---

## 4. Expected Weights & Configuration

- Production checkpoint: `ml_model/weights/brain_mri_model.pth` (do **not** commit `.pth` weights to GitHub; distribute via approved shared drive or Git LFS).
- Metadata config: `configs/model_config.json` (contains architecture, version, class mapping reference, preprocessing reference, validation-selected threshold, and actual validation metrics).
- Class mapping (single source): `configs/class_mapping.json` (`0: glioma`, `1: meningioma`, `2: notumor`, `3: pituitary`; binary `notumor -> 0`, tumors -> `1`).
- Held-out test split (`dataset/splits/test.csv`, 819 images) is strictly preserved for Member 4's independent final evaluation.

---

## 5. Safety & Interpretation Guidelines

- Softmax scores are **not** clinically calibrated probabilities unless calibration has been performed and evaluated.
- Unflagged scans must be displayed as **"Not flagged by the model"**, never **"confirmed medically normal"**.
- Grad-CAM visualizes model attention only — never present it as a confirmed tumor location, boundary, or segmentation.
- Dataset lacks patient identifiers; patient-independent evaluation cannot be guaranteed.
- Predictions are strictly research outputs requiring qualified radiologist verification.
