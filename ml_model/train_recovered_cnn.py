"""Train, validate, evaluate, plot, and promote BaselineCNN on the recovered organizer MRI dataset.

Uses pure PyTorch + Pillow + NumPy + scikit-learn + matplotlib (no torchvision required).
Strictly separates train / validation / held-out test splits and selects the abnormality
flagging threshold on the VALIDATION split only before running the final test evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_model.models.cnn import BaselineCNN

WEIGHTS_DIR = PROJECT_ROOT / "ml_model" / "weights"
REPORTS_DIR = PROJECT_ROOT / "reports"
GRAPHS_DIR = PROJECT_ROOT / "outputs" / "training_graphs"
CONFIGS_DIR = PROJECT_ROOT / "configs"
SPLITS_DIR = PROJECT_ROOT / "dataset" / "splits"

CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
API_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
TUMOR_INDICES = (0, 1, 3)
NORMAL_INDEX = 2


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_preprocessing() -> tuple[tuple[int, int], np.ndarray, np.ndarray, dict[str, Any]]:
    cfg_path = CONFIGS_DIR / "preprocessing_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    size = cfg.get("image_size", [224, 224])
    h, w = int(size[0]), int(size[1])
    norm = cfg.get("normalization", {})
    mean = np.asarray(norm.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    std = np.asarray(norm.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
    return (h, w), mean, std, cfg


def load_class_mapping() -> dict[str, Any]:
    return json.loads((CONFIGS_DIR / "class_mapping.json").read_text(encoding="utf-8"))


def preprocess_pil(img: Image.Image, target_hw: tuple[int, int], mean: np.ndarray, std: np.ndarray, augment: bool = False) -> torch.Tensor:
    rgb = img.convert("RGB")
    if rgb.size != (target_hw[1], target_hw[0]):
        rgb = rgb.resize((target_hw[1], target_hw[0]), resample=Image.Resampling.BILINEAR)
    if augment:
        # Conservative training-only augmentations (no unrealistic anatomical flips/warps)
        angle = random.uniform(-8.0, 8.0)
        tx = random.uniform(-0.05, 0.05) * rgb.size[0]
        ty = random.uniform(-0.05, 0.05) * rgb.size[1]
        rgb = rgb.rotate(angle, resample=Image.Resampling.BILINEAR, translate=(tx, ty), fillcolor=(0, 0, 0))
        if random.random() < 0.7:
            rgb = ImageEnhance.Brightness(rgb).enhance(random.uniform(0.9, 1.1))
        if random.random() < 0.7:
            rgb = ImageEnhance.Contrast(rgb).enhance(random.uniform(0.9, 1.1))
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - mean) / np.where(std == 0, 1.0, std)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class MRISplitDataset(Dataset):
    def __init__(self, csv_path: Path, target_hw: tuple[int, int], mean: np.ndarray, std: np.ndarray, augment: bool = False) -> None:
        self.items: list[tuple[Path, int, str]] = []
        self.target_hw = target_hw
        self.mean = mean
        self.std = std
        self.augment = augment
        with csv_path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                p = PROJECT_ROOT / r["processed_path"]
                if p.is_file():
                    self.items.append((p, int(r["class_label"]), r["image_id"]))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label, _ = self.items[idx]
        with Image.open(path) as img:
            tensor = preprocess_pil(img, self.target_hw, self.mean, self.std, augment=self.augment)
        return tensor, label


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_y: list[int] = []
    all_probs: list[np.ndarray] = []
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        bs = xb.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
        all_y.extend(yb.cpu().numpy().tolist())
        all_probs.append(probs)

    y_true = np.asarray(all_y, dtype=np.int64)
    probs_arr = np.concatenate(all_probs, axis=0)
    y_pred = probs_arr.argmax(axis=1)
    tumor_scores = probs_arr[:, TUMOR_INDICES].sum(axis=1)
    y_bin = (y_true != NORMAL_INDEX).astype(np.int64)

    return {
        "loss": total_loss / max(1, total_n),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs_arr,
        "tumor_scores": tumor_scores,
        "y_bin": y_bin,
    }


def select_flagging_threshold(y_bin: np.ndarray, tumor_scores: np.ndarray) -> tuple[float, dict[str, Any]]:
    candidates = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    best_thr = 0.50
    best_score = -1.0
    best_stats: dict[str, Any] = {}
    for thr in candidates:
        pred_bin = (tumor_scores >= thr).astype(np.int64)
        tp = int(((pred_bin == 1) & (y_bin == 1)).sum())
        tn = int(((pred_bin == 0) & (y_bin == 0)).sum())
        fp = int(((pred_bin == 1) & (y_bin == 0)).sum())
        fn = int(((pred_bin == 0) & (y_bin == 1)).sum())
        sens = tp / max(1, tp + fn)
        spec = tn / max(1, tn + fp)
        # Prioritize balanced sensitivity/specificity (Youden's J) with light boost for high sensitivity
        j_stat = sens + spec - 1.0
        score = j_stat + (0.05 if sens >= 0.90 else 0.0)
        if score > best_score:
            best_score = score
            best_thr = thr
            best_stats = {
                "threshold": thr,
                "sensitivity": round(sens, 4),
                "specificity": round(spec, 4),
                "youdens_j": round(j_stat, 4),
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
            }
    return best_thr, best_stats


def binary_metrics_at(y_bin: np.ndarray, tumor_scores: np.ndarray, thr: float) -> dict[str, Any]:
    pred_bin = (tumor_scores >= thr).astype(np.int64)
    tp = int(((pred_bin == 1) & (y_bin == 1)).sum())
    tn = int(((pred_bin == 0) & (y_bin == 0)).sum())
    fp = int(((pred_bin == 1) & (y_bin == 0)).sum())
    fn = int(((pred_bin == 0) & (y_bin == 1)).sum())
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    auc = float(roc_auc_score(y_bin, tumor_scores)) if len(set(y_bin.tolist())) == 2 else None
    return {
        "threshold": thr,
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def save_plots(history: dict[str, list[float]], test_eval: dict[str, Any], test_bin: dict[str, Any]) -> None:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    # Accuracy curve
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["train_acc"], marker="o", label="Train Accuracy")
    ax.plot(epochs, history["val_acc"], marker="s", label="Validation Accuracy")
    ax.plot(epochs, history["val_macro_f1"], marker="^", linestyle="--", label="Val Macro F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_title("Baseline CNN — Accuracy & Macro F1")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "baseline_cnn_accuracy.png", dpi=140)
    plt.close(fig)

    # Loss curve
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    ax.plot(epochs, history["val_loss"], marker="s", label="Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Baseline CNN — Training & Validation Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "baseline_cnn_loss.png", dpi=140)
    plt.close(fig)

    # Confusion matrix (held-out test)
    cm = confusion_matrix(test_eval["y_true"], test_eval["y_pred"])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(4), CLASS_NAMES, rotation=20)
    ax.set_yticks(range(4), CLASS_NAMES)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title("Baseline CNN — Held-Out Test Confusion Matrix")
    for i in range(4):
        for j in range(4):
            val = cm[i, j]
            ax.text(j, i, str(val), ha="center", va="center", color="white" if val > cm.max() / 2 else "black", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    # Per-class F1
    rep = classification_report(test_eval["y_true"], test_eval["y_pred"], target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    f1s = [rep[c]["f1-score"] for c in CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(CLASS_NAMES, f1s, color=["#0f2942", "#0d9488", "#0284c7", "#475569"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1-Score")
    ax.set_title("Baseline CNN — Held-Out Test Per-Class F1-Score")
    for b, v in zip(bars, f1s):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "per_class_f1.png", dpi=140)
    plt.close(fig)

    # ROC curve (binary tumor vs no tumor)
    if test_bin.get("roc_auc") is not None:
        fpr, tpr, _ = roc_curve(test_eval["y_bin"], test_eval["tumor_scores"])
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, color="#0d9488", lw=2, label=f"ROC (AUC = {test_bin['roc_auc']:.4f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate (Sensitivity)")
        ax.set_title("Baseline CNN — Tumor vs No Tumor ROC (Test Split)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(GRAPHS_DIR / "roc_curve.png", dpi=140)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    target_hw, mean, std, prep_cfg = load_preprocessing()
    class_mapping = load_class_mapping()

    train_ds = MRISplitDataset(SPLITS_DIR / "train.csv", target_hw, mean, std, augment=True)
    val_ds = MRISplitDataset(SPLITS_DIR / "validation.csv", target_hw, mean, std, augment=False)
    test_ds = MRISplitDataset(SPLITS_DIR / "test.csv", target_hw, mean, std, augment=False)
    print(f"DATASETS: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} device={device} threads={torch.get_num_threads()}", flush=True)
    if len(train_ds) == 0 or len(val_ds) == 0 or len(test_ds) == 0:
        print("ERROR: Split dataset is empty.", flush=True)
        return 1

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = BaselineCNN(in_channels=3, num_classes=4, dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    if args.benchmark:
        model.train()
        t0 = time.perf_counter()
        n = 0
        for i, (xb, yb) in enumerate(train_loader):
            optimizer.zero_grad()
            loss = criterion(model(xb.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()
            n += 1
            if n >= 10:
                break
        dt = time.perf_counter() - t0
        est_epoch = (dt / n) * len(train_loader)
        print(f"BENCHMARK: {n} batches in {dt:.2f}s -> est_train_epoch={est_epoch:.1f}s ({len(train_loader)} batches)", flush=True)
        return 0

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    resume_path = WEIGHTS_DIR / "baseline_cnn_resume.pth"
    best_path = WEIGHTS_DIR / "baseline_cnn.pth"

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "learning_rate": [],
        "epoch_duration_sec": [],
    }
    start_epoch = 1
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0

    if args.resume and resume_path.is_file():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        history = ckpt["history"]
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt["best_val_f1"])
        best_epoch = int(ckpt["best_epoch"])
        epochs_no_improve = int(ckpt["epochs_no_improve"])
        print(f"RESUMED from epoch {start_epoch - 1} (best_val_f1={best_val_f1:.4f})", flush=True)

    t_all = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_n = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            bs = xb.size(0)
            tr_loss += float(loss.item()) * bs
            tr_correct += int((logits.argmax(dim=1) == yb).sum().item())
            tr_n += bs

        train_loss = tr_loss / max(1, tr_n)
        train_acc = tr_correct / max(1, tr_n)
        val_eval = evaluate_loader(model, val_loader, criterion, device)
        scheduler.step(val_eval["macro_f1"])
        lr_now = float(optimizer.param_groups[0]["lr"])
        ep_sec = time.perf_counter() - ep_t0

        history["train_loss"].append(round(train_loss, 6))
        history["train_acc"].append(round(train_acc, 6))
        history["val_loss"].append(round(val_eval["loss"], 6))
        history["val_acc"].append(round(val_eval["accuracy"], 6))
        history["val_macro_f1"].append(round(val_eval["macro_f1"], 6))
        history["learning_rate"].append(lr_now)
        history["epoch_duration_sec"].append(round(ep_sec, 2))

        print(
            f"EPOCH {epoch:02d}/{args.epochs:02d} | "
            f"tr_loss={train_loss:.4f} tr_acc={train_acc:.4f} | "
            f"val_loss={val_eval['loss']:.4f} val_acc={val_eval['accuracy']:.4f} "
            f"val_f1={val_eval['macro_f1']:.4f} | lr={lr_now:.6f} | {ep_sec:.1f}s",
            flush=True,
        )

        # Save best checkpoint strictly by validation macro F1
        if val_eval["macro_f1"] > best_val_f1:
            best_val_f1 = val_eval["macro_f1"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "architecture": "baseline_cnn",
                    "model_version": "baseline_cnn-v1.0",
                    "model_state_dict": model.state_dict(),
                    "class_mapping": class_mapping,
                    "preprocessing_config": prep_cfg,
                    "dropout": args.dropout,
                    "best_epoch": best_epoch,
                    "best_val_acc": round(val_eval["accuracy"], 6),
                    "best_val_macro_f1": round(best_val_f1, 6),
                    "best_val_loss": round(val_eval["loss"], 6),
                    "selected_threshold": 0.5,
                },
                best_path,
            )
            print(f"  -> NEW BEST saved to {best_path} (val_f1={best_val_f1:.4f})", flush=True)
        else:
            epochs_no_improve += 1

        # Always save resumable checkpoint after every epoch
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "history": history,
                "best_val_f1": best_val_f1,
                "best_epoch": best_epoch,
                "epochs_no_improve": epochs_no_improve,
            },
            resume_path,
        )

        if epochs_no_improve >= args.patience:
            print(f"EARLY STOPPING triggered at epoch {epoch} (patience={args.patience})", flush=True)
            break

    total_sec = round(time.perf_counter() - t_all, 2)

    # Reload best checkpoint for validation threshold tuning & frozen held-out test evaluation
    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    val_final = evaluate_loader(model, val_loader, criterion, device)
    sel_thr, val_bin = select_flagging_threshold(val_final["y_bin"], val_final["tumor_scores"])
    val_auc = float(roc_auc_score(val_final["y_bin"], val_final["tumor_scores"]))
    val_bin["roc_auc"] = round(val_auc, 4)

    # Update checkpoint with validation-selected threshold and promote
    best_ckpt["selected_threshold"] = sel_thr
    torch.save(best_ckpt, best_path)
    shutil.copy2(best_path, WEIGHTS_DIR / "best_model.pth")
    shutil.copy2(best_path, WEIGHTS_DIR / "brain_mri_model.pth")

    # Frozen held-out test evaluation
    test_final = evaluate_loader(model, test_loader, criterion, device)
    test_bin = binary_metrics_at(test_final["y_bin"], test_final["tumor_scores"], sel_thr)
    test_cm = confusion_matrix(test_final["y_true"], test_final["y_pred"]).tolist()
    test_cls_rep = classification_report(
        test_final["y_true"], test_final["y_pred"], target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )

    val_metrics_out = {
        "model": "baseline_cnn",
        "model_version": "baseline_cnn-v1.0",
        "best_epoch": best_epoch,
        "completed_epochs": len(history["train_loss"]),
        "training_time_sec": total_sec,
        "device": str(device),
        "val_count": len(val_ds),
        "accuracy": round(val_final["accuracy"], 4),
        "macro_precision": round(val_final["macro_precision"], 4),
        "macro_recall": round(val_final["macro_recall"], 4),
        "macro_f1": round(val_final["macro_f1"], 4),
        "weighted_f1": round(val_final["weighted_f1"], 4),
        "loss": round(val_final["loss"], 4),
        "flagging": val_bin,
        "confusion_matrix": confusion_matrix(val_final["y_true"], val_final["y_pred"]).tolist(),
        "per_class": classification_report(
            val_final["y_true"], val_final["y_pred"], target_names=CLASS_NAMES, output_dict=True, zero_division=0
        ),
    }
    test_metrics_out = {
        "model": "baseline_cnn",
        "model_version": "baseline_cnn-v1.0",
        "test_count": len(test_ds),
        "frozen_threshold": sel_thr,
        "accuracy": round(test_final["accuracy"], 4),
        "macro_precision": round(test_final["macro_precision"], 4),
        "macro_recall": round(test_final["macro_recall"], 4),
        "macro_f1": round(test_final["macro_f1"], 4),
        "weighted_f1": round(test_final["weighted_f1"], 4),
        "loss": round(test_final["loss"], 4),
        "flagging": test_bin,
        "confusion_matrix": test_cm,
        "per_class": test_cls_rep,
        "limitation": (
            "Research prototype evaluation on organizer-provided dataset splits without patient IDs; "
            "NOT clinically validated."
        ),
    }

    (REPORTS_DIR / "validation_metrics.json").write_text(json.dumps(val_metrics_out, indent=2), encoding="utf-8")
    (REPORTS_DIR / "test_metrics.json").write_text(json.dumps(test_metrics_out, indent=2), encoding="utf-8")
    (PROJECT_ROOT / "ml_model" / "training_history.json").write_text(
        json.dumps(
            {
                "selected_model": "baseline_cnn",
                "baseline_cnn": {
                    "epochs_completed": len(history["train_loss"]),
                    "best_epoch": best_epoch,
                    "training_time_sec": total_sec,
                    "device": str(device),
                    "history": history,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # classification_report.csv
    with (REPORTS_DIR / "classification_report.csv").open("w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["class", "precision", "recall", "f1_score", "support"])
        for cname in CLASS_NAMES:
            d = test_cls_rep[cname]
            w.writerow([cname, round(d["precision"], 4), round(d["recall"], 4), round(d["f1-score"], 4), int(d["support"])])
        for agg in ("macro avg", "weighted avg"):
            d = test_cls_rep[agg]
            w.writerow([agg, round(d["precision"], 4), round(d["recall"], 4), round(d["f1-score"], 4), int(d["support"])])

    # model_comparison.csv
    with (REPORTS_DIR / "model_comparison.csv").open("w", newline="", encoding="utf-8") as mf:
        w = csv.writer(mf)
        w.writerow(["model", "status", "epochs_completed", "val_accuracy", "val_macro_f1", "val_precision", "val_recall", "val_sensitivity", "val_specificity", "val_roc_auc", "selected"])
        w.writerow([
            "baseline_cnn",
            "trained_verified",
            len(history["train_loss"]),
            val_metrics_out["accuracy"],
            val_metrics_out["macro_f1"],
            val_metrics_out["macro_precision"],
            val_metrics_out["macro_recall"],
            val_bin["sensitivity"],
            val_bin["specificity"],
            val_bin["roc_auc"],
            "YES",
        ])
        w.writerow([
            "resnet18",
            "not_trained_torchvision_missing_on_cpu_host",
            0,
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "NO",
        ])

    # Update configs/model_config.json safely
    model_cfg_path = CONFIGS_DIR / "model_config.json"
    model_cfg = json.loads(model_cfg_path.read_text(encoding="utf-8"))
    model_cfg["model_name"] = "baseline_cnn"
    model_cfg["architecture"] = "baseline_cnn"
    model_cfg["selected_architecture"] = "baseline_cnn"
    model_cfg["model_version"] = "baseline_cnn-v1.0"
    model_cfg["status"] = "trained_verified"
    model_cfg["completed_epochs"] = len(history["train_loss"])
    model_cfg["best_epoch"] = best_epoch
    model_cfg["flagging"]["selected_threshold"] = sel_thr
    model_cfg["validation_metrics"] = {
        "accuracy": val_metrics_out["accuracy"],
        "macro_precision": val_metrics_out["macro_precision"],
        "macro_recall": val_metrics_out["macro_recall"],
        "macro_f1": val_metrics_out["macro_f1"],
        "sensitivity": val_bin["sensitivity"],
        "specificity": val_bin["specificity"],
        "roc_auc": val_bin["roc_auc"],
    }
    model_cfg["test_metrics"] = {
        "accuracy": test_metrics_out["accuracy"],
        "macro_f1": test_metrics_out["macro_f1"],
        "sensitivity": test_bin["sensitivity"],
        "specificity": test_bin["specificity"],
        "roc_auc": test_bin["roc_auc"],
    }
    model_cfg_path.write_text(json.dumps(model_cfg, indent=2), encoding="utf-8")

    # Save training graphs
    save_plots(history, test_final, test_bin)

    # Save reports/training_report.md
    md = (
        "# Training Report — Baseline CNN (Recovered Organizer Dataset)\n\n"
        f"- **Selected Architecture:** `baseline_cnn` (`pretrained=false`, organizer data only)\n"
        f"- **Model Version:** `baseline_cnn-v1.0`\n"
        f"- **Device:** `{device}`\n"
        f"- **Dataset Splits:** train=`{len(train_ds)}`, validation=`{len(val_ds)}`, test=`{len(test_ds)}`\n"
        f"- **Completed Epochs:** `{len(history['train_loss'])}` (best epoch: `{best_epoch}`)\n"
        f"- **Training Time:** `{total_sec:.1f}s`\n"
        f"- **Validation Accuracy:** `{val_metrics_out['accuracy']:.4f}`\n"
        f"- **Validation Macro F1:** `{val_metrics_out['macro_f1']:.4f}`\n"
        f"- **Selected Flagging Threshold (val only):** `{sel_thr}` (sens=`{val_bin['sensitivity']}`, spec=`{val_bin['specificity']}`, AUC=`{val_bin['roc_auc']}`)\n"
        f"- **Held-Out Test Accuracy:** `{test_metrics_out['accuracy']:.4f}`\n"
        f"- **Held-Out Test Macro F1:** `{test_metrics_out['macro_f1']:.4f}`\n"
        f"- **Held-Out Test Binary Flagging:** sens=`{test_bin['sensitivity']}`, spec=`{test_bin['specificity']}`, AUC=`{test_bin['roc_auc']}`\n"
        f"- **Promoted Checkpoint:** `ml_model/weights/brain_mri_model.pth` (`{(WEIGHTS_DIR / 'brain_mri_model.pth').stat().st_size}` bytes)\n"
        "- **ResNet18 Status:** Not trained yet (`torchvision` is not installed in conda `(base)` or `.venv`).\n"
        "- **Limitation:** Organizer dataset lacks patient identifiers; patient-level independence cannot be established. Research prototype only — not clinically validated.\n"
    )
    (REPORTS_DIR / "training_report.md").write_text(md, encoding="utf-8")

    print(
        f"TRAINING COMPLETE! val_acc={val_metrics_out['accuracy']} val_f1={val_metrics_out['macro_f1']} "
        f"test_acc={test_metrics_out['accuracy']} test_f1={test_metrics_out['macro_f1']} "
        f"thr={sel_thr} weights_bytes={(WEIGHTS_DIR / 'brain_mri_model.pth').stat().st_size}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
