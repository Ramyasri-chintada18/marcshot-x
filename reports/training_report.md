# Training Report — Baseline CNN (Recovered Organizer Dataset)

- **Selected Architecture:** `baseline_cnn` (`pretrained=false`, organizer data only)
- **Model Version:** `baseline_cnn-v1.0`
- **Device:** `cpu`
- **Dataset Splits:** train=`3841`, validation=`838`, test=`826`
- **Completed Epochs:** `10` (best epoch: `7`)
- **Training Time:** `1872.1s`
- **Validation Accuracy:** `0.8461`
- **Validation Macro F1:** `0.8418`
- **Selected Flagging Threshold (val only):** `0.8` (sens=`0.9952`, spec=`0.9289`, AUC=`0.996`)
- **Held-Out Test Accuracy:** `0.6719`
- **Held-Out Test Macro F1:** `0.6571`
- **Held-Out Test Binary Flagging:** sens=`0.9789`, spec=`0.8389`, AUC=`0.9897`
- **Promoted Checkpoint:** `ml_model/weights/brain_mri_model.pth` (`1706553` bytes)
- **ResNet18 Status:** Not trained yet (`torchvision` is not installed in conda `(base)` or `.venv`).
- **Limitation:** Organizer dataset lacks patient identifiers; patient-level independence cannot be established. Research prototype only — not clinically validated.
