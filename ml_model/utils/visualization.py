"""Matplotlib/Seaborn plotting utilities for training curves and validation metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, roc_curve


def plot_training_curves(
    history: dict[str, list[float]],
    model_name: str,
    save_path: str | Path,
) -> Path:
    """Save training vs validation loss, accuracy, and macro F1 curves."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[0].set_title(f"{model_name} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CrossEntropyLoss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train Acc", marker="o", markersize=3)
    axes[1].plot(epochs, history["val_acc"], label="Val Acc", marker="s", markersize=3)
    axes[1].set_title(f"{model_name} — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    if "val_macro_f1" in history and history["val_macro_f1"]:
        axes[2].plot(epochs, history["val_macro_f1"], label="Val Macro F1", color="#2ca02c", marker="d", markersize=3)
        axes[2].set_ylim(0.0, 1.05)
        axes[2].set_ylabel("Macro F1")
    axes[2].set_title(f"{model_name} — Validation Macro F1")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(alpha=0.3)
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    model_name: str,
    save_path: str | Path,
) -> Path:
    """Save a confusion matrix heatmap displaying raw counts and row percentages."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cm = np.asarray(cm, dtype=int)
    row_sums = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, np.where(row_sums == 0, 1, row_sums)) * 100.0
    annot = np.array([[f"{cm[i, j]}\n({pct[i, j]:.1f}%)" for j in range(cm.shape[1])] for i in range(cm.shape[0])])

    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Count"},
        ax=ax,
    )
    ax.set_title(f"{model_name} — Validation Confusion Matrix")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_class_metrics(
    per_class: dict[str, dict[str, float]],
    model_name: str,
    save_path: str | Path,
) -> Path:
    """Save grouped bar chart of per-class precision, recall, and F1-score."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    classes = list(per_class.keys())
    precision = [per_class[c]["precision"] for c in classes]
    recall = [per_class[c]["recall"] for c in classes]
    f1 = [per_class[c]["f1"] for c in classes]

    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    b1 = ax.bar(x - width, precision, width, label="Precision")
    b2 = ax.bar(x, recall, width, label="Recall")
    b3 = ax.bar(x + width, f1, width, label="F1-Score")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(f"{model_name} — Class-Wise Validation Performance")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: list[str],
    y_binary_true: np.ndarray,
    tumor_scores: np.ndarray,
    model_name: str,
    save_path: str | Path,
) -> Path:
    """Save multi-class OvR ROC curves and binary tumor-flagging ROC curve."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))

    # Multi-class one-vs-rest
    for idx, cls_name in enumerate(class_names):
        y_bin = (y_true == idx).astype(int)
        if len(np.unique(y_bin)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin, y_prob[:, idx])
        score = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, lw=1.8, label=f"{cls_name} (AUC = {score:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[0].set_title(f"{model_name} — Multi-Class OvR ROC")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="lower right")

    # Binary tumor flagging
    if len(np.unique(y_binary_true)) >= 2:
        fpr_b, tpr_b, _ = roc_curve(y_binary_true, tumor_scores)
        auc_b = auc(fpr_b, tpr_b)
        axes[1].plot(fpr_b, tpr_b, color="#d62728", lw=2.0, label=f"Tumor Score (AUC = {auc_b:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[1].set_title(f"{model_name} — Binary Tumor Flagging ROC")
    axes[1].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[1].set_ylabel("True Positive Rate (Sensitivity)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_threshold_tradeoff(
    threshold_df: pd.DataFrame,
    selected_threshold: float,
    save_path: str | Path,
) -> Path:
    """Plot sensitivity, specificity, and F1 across candidate flagging thresholds."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.plot(threshold_df["threshold"], threshold_df["sensitivity"], marker="o", label="Sensitivity (Tumor Recall)")
    ax.plot(threshold_df["threshold"], threshold_df["specificity"], marker="s", label="Specificity (Normal Recall)")
    ax.plot(threshold_df["threshold"], threshold_df["binary_f1"], marker="^", label="Binary F1")
    ax.axvline(selected_threshold, color="#d62728", linestyle="--", label=f"Selected = {selected_threshold:.2f}")

    ax.set_xlabel("Tumor Score Flagging Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Validation Abnormality Flagging Threshold Trade-off")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    save_path: str | Path,
) -> Path:
    """Save side-by-side comparison bar chart of key validation metrics."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    metrics = ["val_accuracy", "macro_f1", "tumor_sensitivity", "specificity"]
    labels = ["Accuracy", "Macro F1", "Tumor Sensitivity", "Specificity"]

    x = np.arange(len(metrics))
    width = 0.34 if len(comparison_df) == 2 else 0.8 / max(1, len(comparison_df))

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    for i, row in comparison_df.reset_index(drop=True).iterrows():
        offset = (i - (len(comparison_df) - 1) / 2) * width
        vals = [float(row[m]) for m in metrics]
        bars = ax.bar(x + offset, vals, width, label=str(row["model_name"]))
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Validation Model Comparison — Baseline CNN vs ResNet18")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
