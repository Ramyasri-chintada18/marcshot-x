"""Resumable local CPU training pipeline for NeuroAssist AI (Member 2).

Runs end-to-end strictly on CPU using existing Member 1 & Member 2 modules:
1. Trains BaselineCNN (10 epochs) with per-epoch resumable checkpointing -> baseline_cnn.pth
2. Trains ResNet18 from scratch (`pretrained=False`, up to 20 epochs, early stop patience=5)
   with per-epoch resumable checkpointing -> best_model.pth
3. Validates both strictly on `dataset/splits/validation.csv` (test.csv untouched)
4. Compares models & promotes winner -> brain_mri_model.pth + configs/model_config.json
5. Runs real 4-class validation predictions -> outputs/predictions/validation_predictions.json
6. Generates real Grad-CAM heatmaps -> outputs/heatmaps/

Usage (PowerShell):
    .\\.venv\\Scripts\\python.exe -u -m ml_model.train_local_cpu
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from ml_model.compare_models import run_comparison
from ml_model.config import (
    BASELINE_CNN_WEIGHTS,
    BEST_MODEL_WEIGHTS,
    HEATMAPS_DIR,
    PREDICTIONS_DIR,
    PRODUCTION_MODEL_WEIGHTS,
    PROJECT_ROOT,
    TRAINING_GRAPHS_DIR,
    TRAINING_HISTORY_JSON,
    VAL_CSV,
    WEIGHTS_DIR,
    ensure_ml_dirs,
    load_class_mapping,
    load_model_config,
    load_preprocessing_config,
    save_json,
)
from ml_model.gradcam import generate_gradcam
from ml_model.models import build_model
from ml_model.predict import load_model, predict_image
from ml_model.train import build_train_val_loaders
from ml_model.utils.device import get_device_info
from ml_model.utils.seed import set_seed
from ml_model.utils.visualization import plot_training_curves
from ml_model.validate import evaluate_checkpoint


def _train_with_resume(
    *,
    model_name: str,
    epochs: int,
    lr: float,
    batch_size: int,
    patience: int,
    seed: int,
    best_weights_path: Path,
    dropout: float = 0.3,
    weight_decay: float = 1e-4,
    scheduler_patience: int = 2,
) -> dict[str, Any]:
    """Train one model strictly on CPU with per-epoch resumable checkpointing."""
    device = torch.device("cpu")
    device_info = get_device_info(device)
    set_seed(seed, deterministic=True)

    class_mapping = load_class_mapping()
    prep_cfg = load_preprocessing_config()
    model_cfg = load_model_config()
    num_classes = len(class_mapping["idx_to_class"])

    resume_path = WEIGHTS_DIR / f"{model_name}_resume.pth"
    done_flag = WEIGHTS_DIR / f"{model_name}_done.json"

    if done_flag.is_file() and best_weights_path.is_file():
        print(f"[{model_name}] Already completed (found {best_weights_path.name} & {done_flag.name}). Reusing.", flush=True)
        return json.loads(done_flag.read_text(encoding="utf-8"))

    train_loader, val_loader = build_train_val_loaders(
        batch_size=batch_size,
        num_workers=0,
        seed=seed,
        pin_memory=False,
    )

    model = build_model(
        architecture=model_name,
        num_classes=num_classes,
        pretrained=False,
        pretrained_allowed=False,
        dropout=dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=scheduler_patience
    )

    start_epoch = 1
    best_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    elapsed_prev = 0.0
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
        "learning_rate": [],
    }

    if resume_path.is_file():
        print(f"[{model_name}] Resuming from checkpoint: {resume_path}", flush=True)
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        best_f1 = float(state["best_f1"])
        best_val_loss = float(state["best_val_loss"])
        best_epoch = int(state["best_epoch"])
        epochs_no_improve = int(state["epochs_no_improve"])
        elapsed_prev = float(state["elapsed_sec"])
        history = state["history"]

    print(
        f"=== Starting CPU Training: {model_name} | epochs={start_epoch}..{epochs} | "
        f"batch_size={batch_size} | lr={lr} | patience={patience} | pretrained=False ===",
        flush=True,
    )
    t_session = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        ep_start = time.perf_counter()

        # Train epoch
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0
        for b_idx, batch in enumerate(train_loader, start=1):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            bs = labels.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_correct += int((logits.argmax(dim=1) == labels).sum().item())
            tr_total += bs
            if b_idx % 30 == 0 or b_idx == len(train_loader):
                print(
                    f"  [{model_name}] Ep {epoch:02d}/{epochs:02d} batch {b_idx:03d}/{len(train_loader):03d} "
                    f"loss={loss.item():.4f}",
                    flush=True,
                )

        tr_loss = tr_loss_sum / max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)

        # Validation epoch
        model.eval()
        va_loss_sum = 0.0
        va_preds: list[int] = []
        va_labels: list[int] = []
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                labels = batch["label"].to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                bs = labels.size(0)
                va_loss_sum += float(loss.item()) * bs
                va_preds.extend(logits.argmax(dim=1).tolist())
                va_labels.extend(labels.tolist())

        va_loss = va_loss_sum / max(1, len(va_labels))
        va_acc = float(np.mean(np.array(va_preds) == np.array(va_labels)))
        va_f1 = float(f1_score(va_labels, va_preds, average="macro", zero_division=0))
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(va_f1)

        history["train_loss"].append(round(tr_loss, 6))
        history["val_loss"].append(round(va_loss, 6))
        history["train_acc"].append(round(tr_acc, 6))
        history["val_acc"].append(round(va_acc, 6))
        history["val_macro_f1"].append(round(va_f1, 6))
        history["learning_rate"].append(current_lr)

        ep_sec = time.perf_counter() - ep_start
        total_elapsed = elapsed_prev + (time.perf_counter() - t_session)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({ep_sec:.1f}s) | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_macro_f1={va_f1:.4f} | lr={current_lr:.2e}",
            flush=True,
        )

        # Save best checkpoint
        improved = (va_f1 > best_f1) or (abs(va_f1 - best_f1) < 1e-6 and va_loss < best_val_loss)
        if improved:
            best_f1 = va_f1
            best_val_loss = va_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "architecture": model_name,
                    "model_state_dict": model.state_dict(),
                    "class_mapping": class_mapping,
                    "preprocessing_config": prep_cfg,
                    "model_version": model_cfg.get("model_version", "1.0"),
                    "selected_threshold": model_cfg.get("flagging", {}).get("default_threshold_before_tuning", 0.5),
                    "training_config": {
                        "model": model_name,
                        "epochs": epochs,
                        "batch_size": batch_size,
                        "lr": lr,
                        "weight_decay": weight_decay,
                        "dropout": dropout,
                        "seed": seed,
                        "patience": patience,
                        "pretrained": False,
                        "device": "cpu",
                    },
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": round(best_f1, 6),
                    "best_val_loss": round(best_val_loss, 6),
                    "pretrained": False,
                    "dropout": dropout,
                },
                best_weights_path,
            )
            print(f"  -> Saved BEST checkpoint: {best_weights_path} (val_macro_f1={best_f1:.4f})", flush=True)
        else:
            epochs_no_improve += 1

        # Save resumable checkpoint after EVERY epoch (atomic-ish via temp file replace)
        tmp_resume = resume_path.with_suffix(".tmp")
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_f1": best_f1,
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "epochs_no_improve": epochs_no_improve,
                "elapsed_sec": total_elapsed,
                "history": history,
            },
            tmp_resume,
        )
        tmp_resume.replace(resume_path)

        if epochs_no_improve >= patience:
            print(f"[{model_name}] Early stopping triggered at epoch {epoch} (patience={patience}).", flush=True)
            break

    total_elapsed = round(elapsed_prev + (time.perf_counter() - t_session), 2)
    curve_path = TRAINING_GRAPHS_DIR / f"{model_name}_training_curves.png"
    plot_training_curves(history, model_name, curve_path)

    full_history: dict[str, Any] = {}
    if TRAINING_HISTORY_JSON.is_file():
        try:
            full_history = json.loads(TRAINING_HISTORY_JSON.read_text(encoding="utf-8"))
        except Exception:
            full_history = {}

    record = {
        "model_name": model_name,
        "checkpoint_path": str(best_weights_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 6),
        "best_val_loss": round(best_val_loss, 6),
        "training_time_sec": total_elapsed,
        "device_info": device_info,
        "hyperparameters": {
            "batch_size": batch_size,
            "epochs_requested": epochs,
            "epochs_run": len(history["train_loss"]),
            "lr": lr,
            "weight_decay": weight_decay,
            "dropout": dropout,
            "seed": seed,
            "pretrained": False,
        },
        "curves_plot": str(curve_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "history": history,
    }
    full_history[model_name] = record
    save_json(full_history, TRAINING_HISTORY_JSON)
    save_json(record, done_flag)
    print(
        f"=== Finished {model_name} in {total_elapsed:.1f}s | best_epoch={best_epoch} | best_val_macro_f1={best_f1:.4f} ===",
        flush=True,
    )
    return record


def main() -> None:
    ensure_ml_dirs()
    print("NeuroAssist AI — Local CPU Training Started", flush=True)
    print(f"PyTorch: {torch.__version__} | Threads: {torch.get_num_threads()}", flush=True)

    # 1. Baseline CNN (10 epochs)
    _train_with_resume(
        model_name="baseline_cnn",
        epochs=10,
        lr=1e-3,
        batch_size=32,
        patience=5,
        seed=42,
        best_weights_path=BASELINE_CNN_WEIGHTS,
    )

    # 2. ResNet18 from scratch (up to 20 epochs, patience=5)
    _train_with_resume(
        model_name="resnet18",
        epochs=20,
        lr=1e-4,
        batch_size=32,
        patience=5,
        seed=42,
        best_weights_path=BEST_MODEL_WEIGHTS,
    )

    # 3. Validate both strictly on validation.csv (test.csv untouched!)
    print("=== Validating BaselineCNN ===", flush=True)
    evaluate_checkpoint(weights_path=BASELINE_CNN_WEIGHTS, model_label="baseline_cnn", device_pref="cpu", batch_size=32)
    print("=== Validating ResNet18 ===", flush=True)
    evaluate_checkpoint(weights_path=BEST_MODEL_WEIGHTS, model_label="resnet18", device_pref="cpu", batch_size=32)

    # 4. Compare & promote winner -> brain_mri_model.pth + configs/model_config.json + reports/
    print("=== Comparing Models & Promoting Winner ===", flush=True)
    run_comparison()

    # 5. Real predictions + Grad-CAM on 1 representative validation image per class
    print("=== Generating Real 4-Class Validation Predictions & Grad-CAM ===", flush=True)
    bundle = load_model(weights_path=PRODUCTION_MODEL_WEIGHTS, device="cpu")
    val_df = pd.read_csv(VAL_CSV)
    preds: list[dict[str, Any]] = []
    for cls_name in ("Glioma", "Meningioma", "No Tumor", "Pituitary"):
        row = val_df[val_df["canonical_class"] == cls_name].iloc[0]
        img_p = PROJECT_ROOT / str(row["processed_path"])
        pred = predict_image(img_p, image_id=str(row["image_id"]), bundle=bundle)
        assert pred["mock"] is False
        preds.append(pred)
        cam_out = HEATMAPS_DIR / f"{row['image_id']}_gradcam.png"
        generate_gradcam(img_p, output_path=cam_out, bundle=bundle)
        print(f"  {row['image_id']} ({cls_name}) -> pred={pred['predicted_class']} ({pred['prediction_score']:.3f}), cam={cam_out.name}", flush=True)

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    out_pred = PREDICTIONS_DIR / "validation_predictions.json"
    out_pred.write_text(json.dumps(preds, indent=2), encoding="utf-8")
    print(f"Saved real predictions to {out_pred}", flush=True)
    print("=== ALL LOCAL CPU TRAINING & ARTIFACT GENERATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
