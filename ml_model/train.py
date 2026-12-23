"""Training script for NeuroAssist AI Baseline CNN and ResNet18 models.

Key guarantees:
- Uses Member 1's `data_pipeline.data_loader.create_dataloaders()` and configs.
- Trains strictly on `train.csv` and selects best checkpoint on `validation.csv`
  using macro F1-score. **Never reads `test.csv`.**
- Uses `nn.CrossEntropyLoss` on raw logits (no softmax before loss).
- Trains ResNet18 from scratch by default (`pretrained=False`).
- Supports CUDA mixed precision (AMP), ReduceLROnPlateau, early stopping,
  TensorBoard logging, class weighting (from train split only), and checkpointing.

Examples:
    python -m ml_model.train --model baseline_cnn --epochs 20 --batch-size 32
    python -m ml_model.train --model resnet18 --epochs 20 --batch-size 32 --lr 0.0001
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_pipeline.data_loader import BrainMRIDataset
from data_pipeline.preprocessing import get_eval_transforms, get_train_transforms
from ml_model.config import (
    BASELINE_CNN_WEIGHTS,
    BEST_MODEL_WEIGHTS,
    PROJECT_ROOT,
    TENSORBOARD_DIR,
    TRAINING_GRAPHS_DIR,
    TRAINING_HISTORY_JSON,
    TRAIN_CSV,
    VAL_CSV,
    ensure_ml_dirs,
    load_class_mapping,
    load_model_config,
    load_preprocessing_config,
    save_json,
)
from ml_model.models import build_model
from ml_model.utils.device import clear_memory, get_device, get_device_info
from ml_model.utils.seed import set_seed
from ml_model.utils.visualization import plot_training_curves


def compute_train_class_weights(train_csv: Path, num_classes: int, device: torch.device) -> torch.Tensor:
    """Compute balanced inverse-frequency class weights from the training split ONLY."""
    df = pd.read_csv(train_csv)
    counts = np.array([(df["class_label"] == i).sum() for i in range(num_classes)], dtype=np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def build_train_val_loaders(
    batch_size: int,
    num_workers: int,
    seed: int,
    pin_memory: bool,
) -> tuple[DataLoader, DataLoader]:
    """Build ONLY train and validation DataLoaders (test split is untouched)."""
    train_ds = BrainMRIDataset(manifest_csv=TRAIN_CSV, transform=get_train_transforms(), root_dir=PROJECT_ROOT, use_processed=True)
    val_ds = BrainMRIDataset(manifest_csv=VAL_CSV, transform=get_eval_transforms(), root_dir=PROJECT_ROOT, use_processed=True)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, val_loader


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
    use_amp: bool,
    epoch: int,
    total_epochs: int,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    bar = tqdm(loader, desc=f"Epoch {epoch:02d}/{total_epochs:02d} [Train]", leave=False)
    for batch in bar:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if use_amp and scaler is not None:
            with torch.amp.autocast(device_type="cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_size
        bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct / max(1, total):.4f}")

    return running_loss / max(1, total), correct / max(1, total)


@torch.no_grad()
def _validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    total_epochs: int,
) -> tuple[float, float, float]:
    model.eval()
    running_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    bar = tqdm(loader, desc=f"Epoch {epoch:02d}/{total_epochs:02d} [Val]  ", leave=False)
    for batch in bar:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        if use_amp:
            with torch.amp.autocast(device_type="cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
        else:
            logits = model(images)
            loss = criterion(logits, labels)

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        all_preds.extend(logits.argmax(dim=1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    total = len(all_labels)
    val_loss = running_loss / max(1, total)
    val_acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    val_macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    return val_loss, val_acc, val_macro_f1


def train_model(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full training run with early stopping and full checkpoint metadata."""
    ensure_ml_dirs()
    set_seed(args.seed, deterministic=True)

    device = get_device(args.device)
    device_info = get_device_info(device)
    use_amp = bool(args.amp and device.type == "cuda")

    class_mapping = load_class_mapping()
    prep_cfg = load_preprocessing_config()
    model_cfg = load_model_config()
    num_classes = len(class_mapping["idx_to_class"])

    print(f"=== NeuroAssist AI Training: {args.model} ===")
    print(f"Device: {device_info}")
    print(f"Pretrained: {args.pretrained} (allowed={args.pretrained_allowed})")
    print(f"Hyperparameters: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}, seed={args.seed}, amp={use_amp}")

    train_loader, val_loader = build_train_val_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(
        architecture=args.model,
        num_classes=num_classes,
        pretrained=args.pretrained,
        pretrained_allowed=args.pretrained_allowed,
        dropout=args.dropout,
    ).to(device)

    if args.freeze_backbone and hasattr(model, "freeze_backbone"):
        model.freeze_backbone()
        print("Backbone frozen; training classification head only.")

    class_weights = (
        compute_train_class_weights(TRAIN_CSV, num_classes, device)
        if args.use_class_weights
        else None
    )
    if class_weights is not None:
        print(f"Using train-only class weights: {class_weights.cpu().tolist()}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=args.scheduler_patience
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # Optional TensorBoard writer
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(TENSORBOARD_DIR / args.model))
    except ImportError:
        pass

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
        "learning_rate": [],
    }

    best_f1 = -1.0
    best_epoch = 0
    best_val_loss = float("inf")
    epochs_no_improve = 0
    save_path = Path(args.output_weights) if args.output_weights else (
        BASELINE_CNN_WEIGHTS if args.model == "baseline_cnn" else BEST_MODEL_WEIGHTS
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)

    start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = _train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler, use_amp, epoch, args.epochs
        )
        va_loss, va_acc, va_f1 = _validate_one_epoch(
            model, val_loader, criterion, device, use_amp, epoch, args.epochs
        )
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(va_f1)

        history["train_loss"].append(round(tr_loss, 6))
        history["val_loss"].append(round(va_loss, 6))
        history["train_acc"].append(round(tr_acc, 6))
        history["val_acc"].append(round(va_acc, 6))
        history["val_macro_f1"].append(round(va_f1, 6))
        history["learning_rate"].append(float(current_lr))

        if writer is not None:
            writer.add_scalars("Loss", {"train": tr_loss, "val": va_loss}, epoch)
            writer.add_scalars("Accuracy", {"train": tr_acc, "val": va_acc}, epoch)
            writer.add_scalar("MacroF1/val", va_f1, epoch)
            writer.add_scalar("LR", current_lr, epoch)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_macro_f1={va_f1:.4f} | lr={current_lr:.2e}"
        )

        improved = (va_f1 > best_f1) or (abs(va_f1 - best_f1) < 1e-6 and va_loss < best_val_loss)
        if improved:
            best_f1 = va_f1
            best_val_loss = va_loss
            best_epoch = epoch
            epochs_no_improve = 0
            checkpoint = {
                "architecture": args.model,
                "model_state_dict": model.state_dict(),
                "class_mapping": class_mapping,
                "preprocessing_config": prep_cfg,
                "model_version": model_cfg.get("model_version", "1.0"),
                "selected_threshold": model_cfg.get("flagging", {}).get("default_threshold_before_tuning", 0.5),
                "training_config": vars(args),
                "best_epoch": best_epoch,
                "best_val_macro_f1": round(best_f1, 6),
                "best_val_loss": round(best_val_loss, 6),
                "pretrained": bool(args.pretrained),
                "dropout": float(args.dropout),
            }
            torch.save(checkpoint, save_path)
            print(f"  -> Saved new best checkpoint to {save_path} (val_macro_f1={best_f1:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping triggered at epoch {epoch} (patience={args.patience}).")
                break

    elapsed_sec = round(time.perf_counter() - start_time, 2)
    if writer is not None:
        writer.close()

    # Save training curves
    curve_path = TRAINING_GRAPHS_DIR / f"{args.model}_training_curves.png"
    plot_training_curves(history, args.model, curve_path)

    # Merge into ml_model/training_history.json
    full_history: dict[str, Any] = {}
    if TRAINING_HISTORY_JSON.is_file():
        import json

        try:
            full_history = json.loads(TRAINING_HISTORY_JSON.read_text(encoding="utf-8"))
        except Exception:
            full_history = {}

    run_record = {
        "model_name": args.model,
        "checkpoint_path": str(save_path.relative_to(PROJECT_ROOT)).replace("\\", "/") if save_path.is_relative_to(PROJECT_ROOT) else str(save_path),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 6),
        "best_val_loss": round(best_val_loss, 6),
        "training_time_sec": elapsed_sec,
        "device_info": device_info,
        "hyperparameters": {
            "batch_size": args.batch_size,
            "epochs_requested": args.epochs,
            "epochs_run": len(history["train_loss"]),
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "seed": args.seed,
            "use_class_weights": args.use_class_weights,
            "pretrained": args.pretrained,
        },
        "curves_plot": str(curve_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "history": history,
    }
    full_history[args.model] = run_record
    save_json(full_history, TRAINING_HISTORY_JSON)
    clear_memory()
    print(f"Training complete in {elapsed_sec:.1f}s. Best epoch={best_epoch}, val_macro_f1={best_f1:.4f}")
    return run_record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train NeuroAssist AI brain MRI classifier.")
    parser.add_argument("--model", choices=["baseline_cnn", "resnet18"], default="resnet18")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--scheduler-patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--amp", action="store_true", default=True, help="Enable mixed precision on CUDA.")
    parser.add_argument("--no-amp", action="store_false", dest="amp")
    parser.add_argument("--use-class-weights", action="store_true", default=False)
    parser.add_argument("--pretrained", action="store_true", default=False, help="Disabled unless challenge allows.")
    parser.add_argument("--pretrained-allowed", action="store_true", default=False, help="Explicit rule override.")
    parser.add_argument("--freeze-backbone", action="store_true", default=False)
    parser.add_argument("--output-weights", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    train_model(parse_args())
