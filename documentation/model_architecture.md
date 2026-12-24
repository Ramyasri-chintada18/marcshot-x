# NeuroAssist AI — Model Architecture

> **Research Prototype Notice:** Both models are trained **strictly from scratch (`pretrained=False`)** on the organizer-provided brain MRI dataset only (no external datasets or ImageNet weights).

## 1. Input & Class Mapping
- **Input Tensor:** `(batch_size, 3, 224, 224)` RGB, normalized with mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
- **Classes (`configs/class_mapping.json`):**
  - `0` → `Glioma` (`glioma`, tumor)
  - `1` → `Meningioma` (`meningioma`, tumor)
  - `2` → `No Tumor` (`notumor`, normal)
  - `3` → `Pituitary` (`pituitary`, tumor)
- **Abnormality Score:** `tumor_score = P(glioma) + P(meningioma) + P(pituitary)` compared against validation-selected threshold.

## 2. Dataset (Frozen Recovered Splits)
- Source: `Mars-Shot-X-Dataset-` (`5,712` raw images; `207` exact duplicates quarantined → **`5,505`** unique `224×224` PNGs).
- Splits (`0` SHA, pixel, and leakage-group overlap):
  - `train`: **`3,841`** (`Glioma=913, Meningioma=933, No Tumor=984, Pituitary=1011`)
  - `validation`: **`838`** (`Glioma=210, Meningioma=200, No Tumor=211, Pituitary=217`)
  - `test`: **`826`** (`Glioma=198, Meningioma=200, No Tumor=211, Pituitary=217`)
- **Limitation:** Patient identifiers are absent, so patient-level independence cannot be established.

## 3. Model 1 — BaselineCNN (`ml_model/models/cnn.py`)
- 4 convolutional blocks: `Conv2d(3→32→64→128→256, k=3, pad=1, bias=False)` + `BatchNorm2d` + `ReLU` + `MaxPool2d(2)`.
- `AdaptiveAvgPool2d((1, 1))` → `Flatten` → `Dropout(0.5)` → `Linear(256, 128)` → `ReLU` → `Dropout(0.3)` → `Linear(128, 4)`.
- **Grad-CAM target layer:** `block4[0]`.

## 4. Model 2 — BrainMRIResNet18 (`ml_model/models/resnet.py`)
- `torchvision.models.resnet18(weights=None)` (`pretrained=False`) with replaced classifier head: `Dropout(0.3)` → `Linear(512, 4)`.
- **Grad-CAM target layer:** `backbone.layer4[-1].conv2`.

## 5. Selection & Promotion Policy
- Both models are compared **strictly on the frozen `validation` split (`838` images)**.
- Winner selected by **validation macro F1-score** (tie-breaker: binary tumor sensitivity).
- Abnormality threshold swept on validation data only (`0.20..0.80`), frozen before final held-out test evaluation (`826` images).
- Winning checkpoint promoted to `ml_model/weights/brain_mri_model.pth`.
