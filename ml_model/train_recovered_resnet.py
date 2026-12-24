"""Train ResNet18 (pretrained=False) on the exact same frozen splits, then compare vs BaselineCNN.

Strict protocol:
- Uses the exact same frozen train=3,841 and validation=838 splits as BaselineCNN.
- Pretrained ImageNet weights are strictly disabled (pretrained=False).
- Compares BaselineCNN and ResNet18 strictly on the VALIDATION split.
- Selects the best model & abnormality flagging threshold from VALIDATION data only.
- Evaluates the frozen selected model on the held-out TEST split (826 images).
- Generates comparison tables, validation/test metrics, plots, and updates configs/model_config.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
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
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_model.models.cnn import BaselineCNN
from ml_model.models.resnet import BrainMRIResNet18
from ml_model.train_recovered_cnn import (
    CLASS_NAMES,
    CONFIGS_DIR,
    GRAPHS_DIR,
    MRISplitDataset,
    REPORTS_DIR,
    SPLITS_DIR,
    WEIGHTS_DIR,
    binary_metrics_at,
    evaluate_loader,
    load_class_mapping,
    load_preprocessing,
    seed_everything,
    select_flagging_threshold,
)


def _plot_comparison(cnn_val: dict[str, Any], res_val: dict[str, Any], winner_name: str, hist_cnn: dict, hist_res: dict, test_eval: dict[str, Any], test_bin: dict[str, Any]) -> None:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    # ResNet18 curves
    ep_r = list(range(1, len(hist_res["train_loss"]) + 1))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ep_r, hist_res["train_acc"], marker="o", label="Train Acc")
    ax.plot(ep_r, hist_res["val_acc"], marker="s", label="Val Acc")
    ax.plot(ep_r, hist_res["val_macro_f1"], marker="^", linestyle="--", label="Val Macro F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_title("ResNet18 (from scratch) — Accuracy & Macro F1")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "resnet18_accuracy.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ep_r, hist_res["train_loss"], marker="o", label="Train Loss")
    ax.plot(ep_r, hist_res["val_loss"], marker="s", label="Val Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("ResNet18 (from scratch) — Training & Validation Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "resnet18_loss.png", dpi=140)
    plt.close(fig)

    # CNN vs ResNet18 validation bar comparison
    metrics = ["accuracy", "macro_f1", "macro_precision", "macro_recall"]
    labels = ["Val Acc", "Val Macro F1", "Val Precision", "Val Recall"]
    x = np.arange(len(metrics))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - w / 2, [cnn_val[m] for m in metrics], w, label="BaselineCNN", color="#0f2942")
    b2 = ax.bar(x + w / 2, [res_val[m] for m in metrics], w, label="ResNet18", color="#0d9488")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(f"BaselineCNN vs ResNet18 (Validation Split) — Winner: {winner_name}")
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "model_comparison.png", dpi=140)
    plt.close(fig)

    # Winner confusion matrix
    cm = confusion_matrix(test_eval["y_true"], test_eval["y_pred"])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(4), CLASS_NAMES, rotation=20)
    ax.set_yticks(range(4), CLASS_NAMES)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(f"{winner_name} — Held-Out Test Confusion Matrix")
    for i in range(4):
        for j in range(4):
            val = cm[i, j]
            ax.text(j, i, str(val), ha="center", va="center", color="white" if val > cm.max() / 2 else "black", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    # Winner ROC curve
    if test_bin.get("roc_auc") is not None:
        fpr, tpr, _ = roc_curve(test_eval["y_bin"], test_eval["tumor_scores"])
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, color="#0d9488", lw=2, label=f"{winner_name} ROC (AUC={test_bin['roc_auc']:.4f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"{winner_name} — Tumor vs No Tumor ROC (Test Split)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(GRAPHS_DIR / "roc_curve.png", dpi=140)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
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
    print(f"RESNET18 DATASETS: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} device={device}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = BrainMRIResNet18(num_classes=4, pretrained=False, dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    if args.benchmark:
        model.train()
        t0 = time.perf_counter()
        n = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()
            n += 1
            if n >= 5:
                break
        dt = time.perf_counter() - t0
        print(f"RESNET18 BENCHMARK: {n} batches in {dt:.2f}s -> est_train_epoch={(dt / n) * len(train_loader):.1f}s ({len(train_loader)} batches)", flush=True)
        return 0

    best_path = WEIGHTS_DIR / "resnet18.pth"
    resume_path = WEIGHTS_DIR / "resnet18_resume.pth"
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
        print(f"RESUMED ResNet18 from epoch {start_epoch - 1}", flush=True)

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
            f"RESNET EPOCH {epoch:02d}/{args.epochs:02d} | "
            f"tr_loss={train_loss:.4f} tr_acc={train_acc:.4f} | "
            f"val_loss={val_eval['loss']:.4f} val_acc={val_eval['accuracy']:.4f} "
            f"val_f1={val_eval['macro_f1']:.4f} | lr={lr_now:.6f} | {ep_sec:.1f}s",
            flush=True,
        )

        if val_eval["macro_f1"] > best_val_f1:
            best_val_f1 = val_eval["macro_f1"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "architecture": "resnet18",
                    "model_version": "resnet18-v1.0",
                    "model_state_dict": model.state_dict(),
                    "class_mapping": class_mapping,
                    "preprocessing_config": prep_cfg,
                    "dropout": args.dropout,
                    "best_epoch": best_epoch,
                    "best_val_acc": round(val_eval["accuracy"], 6),
                    "best_val_macro_f1": round(best_val_f1, 6),
                    "best_val_loss": round(val_eval["loss"], 6),
                    "selected_threshold": 0.5,
                    "pretrained": False,
                },
                best_path,
            )
            print(f"  -> NEW BEST ResNet18 saved (val_f1={best_val_f1:.4f})", flush=True)
        else:
            epochs_no_improve += 1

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
            print(f"EARLY STOPPING ResNet18 at epoch {epoch}", flush=True)
            break

    total_sec = round(time.perf_counter() - t_all, 2)

    # Compare BaselineCNN vs ResNet18 STRICTLY on validation split
    cnn_ckpt = torch.load(WEIGHTS_DIR / "baseline_cnn.pth", map_location=device, weights_only=False)
    cnn_model = BaselineCNN(in_channels=3, num_classes=4, dropout=float(cnn_ckpt.get("dropout", 0.3))).to(device)
    cnn_model.load_state_dict(cnn_ckpt["model_state_dict"])
    cnn_val = evaluate_loader(cnn_model, val_loader, criterion, device)
    cnn_thr, cnn_val_bin = select_flagging_threshold(cnn_val["y_bin"], cnn_val["tumor_scores"])
    cnn_val_bin["roc_auc"] = round(float(roc_auc_score(cnn_val["y_bin"], cnn_val["tumor_scores"])), 4)

    res_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    res_model = BrainMRIResNet18(num_classes=4, pretrained=False, dropout=float(res_ckpt.get("dropout", 0.3))).to(device)
    res_model.load_state_dict(res_ckpt["model_state_dict"])
    res_val = evaluate_loader(res_model, val_loader, criterion, device)
    res_thr, res_val_bin = select_flagging_threshold(res_val["y_bin"], res_val["tumor_scores"])
    res_val_bin["roc_auc"] = round(float(roc_auc_score(res_val["y_bin"], res_val["tumor_scores"])), 4)

    # Winner strictly by validation macro F1 (tie-break by binary sensitivity)
    if (res_val["macro_f1"], res_val_bin["sensitivity"]) >= (cnn_val["macro_f1"], cnn_val_bin["sensitivity"]):
        winner_name, winner_model, winner_ckpt, winner_path, winner_val, winner_thr, winner_bin = (
            "resnet18", res_model, res_ckpt, best_path, res_val, res_thr, res_val_bin
        )
    else:
        winner_name, winner_model, winner_ckpt, winner_path, winner_val, winner_thr, winner_bin = (
            "baseline_cnn", cnn_model, cnn_ckpt, WEIGHTS_DIR / "baseline_cnn.pth", cnn_val, cnn_thr, cnn_val_bin
        )

    winner_ckpt["selected_threshold"] = winner_thr
    torch.save(winner_ckpt, winner_path)
    shutil.copy2(winner_path, WEIGHTS_DIR / "best_model.pth")
    shutil.copy2(winner_path, WEIGHTS_DIR / "brain_mri_model.pth")

    # Frozen held-out test evaluation
    test_eval = evaluate_loader(winner_model, test_loader, criterion, device)
    test_bin = binary_metrics_at(test_eval["y_bin"], test_eval["tumor_scores"], winner_thr)
    test_cm = confusion_matrix(test_eval["y_true"], test_eval["y_pred"]).tolist()
    test_cls_rep = classification_report(test_eval["y_true"], test_eval["y_pred"], target_names=CLASS_NAMES, output_dict=True, zero_division=0)

    # Persist comparison CSV, metrics JSON, training history, plots, and model_config.json
    hist_path = PROJECT_ROOT / "ml_model" / "training_history.json"
    combined_hist = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.is_file() else {}
    combined_hist["selected_model"] = winner_name
    combined_hist["resnet18"] = {
        "epochs_completed": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "training_time_sec": total_sec,
        "device": str(device),
        "history": history,
    }
    hist_path.write_text(json.dumps(combined_hist, indent=2), encoding="utf-8")

    with (REPORTS_DIR / "model_comparison.csv").open("w", newline="", encoding="utf-8") as mf:
        w = csv.writer(mf)
        w.writerow(["model", "status", "val_accuracy", "val_macro_f1", "val_precision", "val_recall", "val_sensitivity", "val_specificity", "val_roc_auc", "selected"])
        w.writerow(["baseline_cnn", "trained_verified", round(cnn_val["accuracy"], 4), round(cnn_val["macro_f1"], 4), round(cnn_val["macro_precision"], 4), round(cnn_val["macro_recall"], 4), cnn_val_bin["sensitivity"], cnn_val_bin["specificity"], cnn_val_bin["roc_auc"], "YES" if winner_name == "baseline_cnn" else "NO"])
        w.writerow(["resnet18", "trained_verified", round(res_val["accuracy"], 4), round(res_val["macro_f1"], 4), round(res_val["macro_precision"], 4), round(res_val["macro_recall"], 4), res_val_bin["sensitivity"], res_val_bin["specificity"], res_val_bin["roc_auc"], "YES" if winner_name == "resnet18" else "NO"])

    val_metrics_out = {
        "selected_model": winner_name,
        "baseline_cnn": {"accuracy": round(cnn_val["accuracy"], 4), "macro_f1": round(cnn_val["macro_f1"], 4), "flagging": cnn_val_bin},
        "resnet18": {"accuracy": round(res_val["accuracy"], 4), "macro_f1": round(res_val["macro_f1"], 4), "flagging": res_val_bin},
        "winner_threshold": winner_thr,
    }
    test_metrics_out = {
        "model": winner_name,
        "model_version": winner_ckpt["model_version"],
        "test_count": len(test_ds),
        "frozen_threshold": winner_thr,
        "accuracy": round(test_eval["accuracy"], 4),
        "macro_precision": round(test_eval["macro_precision"], 4),
        "macro_recall": round(test_eval["macro_recall"], 4),
        "macro_f1": round(test_eval["macro_f1"], 4),
        "weighted_f1": round(test_eval["weighted_f1"], 4),
        "flagging": test_bin,
        "confusion_matrix": test_cm,
        "per_class": test_cls_rep,
    }
    (REPORTS_DIR / "validation_metrics.json").write_text(json.dumps(val_metrics_out, indent=2), encoding="utf-8")
    (REPORTS_DIR / "test_metrics.json").write_text(json.dumps(test_metrics_out, indent=2), encoding="utf-8")

    cfg_path = CONFIGS_DIR / "model_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["model_name"] = winner_name
    cfg["architecture"] = winner_name
    cfg["selected_architecture"] = winner_name
    cfg["model_version"] = winner_ckpt["model_version"]
    cfg["status"] = "trained_verified"
    cfg["flagging"]["selected_threshold"] = winner_thr
    cfg["validation_metrics"] = {"accuracy": round(winner_val["accuracy"], 4), "macro_f1": round(winner_val["macro_f1"], 4), **winner_bin}
    cfg["test_metrics"] = {"accuracy": round(test_eval["accuracy"], 4), "macro_f1": round(test_eval["macro_f1"], 4), **test_bin}
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    _plot_comparison(cnn_val, res_val, winner_name, combined_hist.get("baseline_cnn", {}).get("history", {}), history, test_eval, test_bin)
    print(f"COMPARISON COMPLETE! WINNER={winner_name} cnn_f1={cnn_val['macro_f1']:.4f} resnet_f1={res_val['macro_f1']:.4f} test_acc={test_eval['accuracy']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
