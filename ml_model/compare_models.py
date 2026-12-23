"""Compare Baseline CNN and ResNet18 on validation metrics and promote the winner.

Reads actual metrics from ``reports/validation_metrics.json`` and
``ml_model/training_history.json`` (never fabricates values), promotes the best
checkpoint to ``ml_model/weights/brain_mri_model.pth``, updates
``configs/model_config.json``, and writes ``reports/model_comparison.csv`` and
``reports/training_report.md``.

Usage:
    python -m ml_model.compare_models
"""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from ml_model.config import (
    MODEL_COMPARISON_CSV,
    MODEL_CONFIG_PATH,
    PRODUCTION_MODEL_WEIGHTS,
    PROJECT_ROOT,
    TRAINING_GRAPHS_DIR,
    TRAINING_HISTORY_JSON,
    TRAINING_REPORT_MD,
    VALIDATION_METRICS_JSON,
    ensure_ml_dirs,
    load_model_config,
    save_json,
)
from ml_model.utils.device import get_device
from ml_model.utils.visualization import plot_model_comparison
from ml_model.validate import load_checkpoint_model


def _verify_checkpoint_roundtrip(src_path: Path, dst_path: Path, device: torch.device) -> float:
    """Confirm predictions match before and after promoting the checkpoint."""
    torch.manual_seed(42)
    synthetic_input = torch.randn(2, 3, 224, 224, device=device)

    m_src, _ = load_checkpoint_model(src_path, device)
    m_dst, _ = load_checkpoint_model(dst_path, device)
    with torch.no_grad():
        out_src = m_src(synthetic_input)
        out_dst = m_dst(synthetic_input)
    max_diff = float((out_src - out_dst).abs().max().item())
    if max_diff > 1e-6:
        raise RuntimeError(f"Checkpoint roundtrip prediction mismatch: max_diff={max_diff}")
    return max_diff


def select_winner(df: pd.DataFrame) -> tuple[pd.Series, str]:
    """Select the best model prioritizing missed tumors (sensitivity/FN) and macro F1.

    Composite ranking score:
        0.40 * tumor_sensitivity + 0.35 * macro_f1 + 0.15 * specificity + 0.10 * val_accuracy
    """
    scored = df.copy()
    scored["composite_score"] = (
        0.40 * scored["tumor_sensitivity"]
        + 0.35 * scored["macro_f1"]
        + 0.15 * scored["specificity"]
        + 0.10 * scored["val_accuracy"]
    )
    winner = scored.sort_values(
        by=["composite_score", "tumor_sensitivity", "macro_f1", "false_negatives"],
        ascending=[False, False, False, True],
    ).iloc[0]
    rationale = (
        f"Selected **{winner['model_name']}** based on highest validation composite score "
        f"({winner['composite_score']:.4f}; weights: 0.40*sensitivity + 0.35*macro_f1 + "
        f"0.15*specificity + 0.10*accuracy), achieving tumor sensitivity={winner['tumor_sensitivity']:.4f} "
        f"(FN={int(winner['false_negatives'])}), specificity={winner['specificity']:.4f} "
        f"(FP={int(winner['false_positives'])}), and macro F1={winner['macro_f1']:.4f}."
    )
    return winner, rationale


def run_comparison() -> dict[str, Any]:
    """Compare all validated models, promote winner, and write reports."""
    ensure_ml_dirs()
    if not VALIDATION_METRICS_JSON.is_file():
        raise FileNotFoundError(
            f"Validation metrics not found at {VALIDATION_METRICS_JSON}. "
            "Run ml_model/train.py and ml_model/validate.py first."
        )

    val_data: dict[str, Any] = json.loads(VALIDATION_METRICS_JSON.read_text(encoding="utf-8"))
    if not val_data:
        raise ValueError("reports/validation_metrics.json is empty.")

    hist_data: dict[str, Any] = {}
    if TRAINING_HISTORY_JSON.is_file():
        hist_data = json.loads(TRAINING_HISTORY_JSON.read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    for name, metrics in val_data.items():
        b_sel = metrics["binary_flagging_selected"]
        train_time = hist_data.get(name, {}).get("training_time_sec")
        rows.append(
            {
                "model_name": name,
                "architecture": metrics["architecture"],
                "val_accuracy": metrics["val_accuracy"],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
                "macro_f1": metrics["macro_f1"],
                "macro_roc_auc_ovr": metrics.get("macro_roc_auc_ovr"),
                "binary_roc_auc": metrics.get("binary_roc_auc"),
                "selected_threshold": metrics["selected_threshold"],
                "tumor_sensitivity": b_sel["sensitivity"],
                "specificity": b_sel["specificity"],
                "false_negatives": b_sel["fn"],
                "false_positives": b_sel["fp"],
                "model_size_mb": metrics["model_size_mb"],
                "avg_inference_ms_per_image": metrics["avg_inference_ms_per_image"],
                "training_time_sec": train_time,
                "weights_path": metrics["weights_path"],
            }
        )

    comparison_df = pd.DataFrame(rows)
    winner, rationale = select_winner(comparison_df)

    comparison_df.to_csv(MODEL_COMPARISON_CSV, index=False)
    plot_path = plot_model_comparison(comparison_df, TRAINING_GRAPHS_DIR / "model_comparison.png")

    # Promote winning checkpoint to ml_model/weights/brain_mri_model.pth with tuned threshold
    winner_name = str(winner["model_name"])
    winner_metrics = val_data[winner_name]
    src_weights = PROJECT_ROOT / str(winner["weights_path"])
    if not src_weights.is_file():
        raise FileNotFoundError(f"Winning checkpoint missing: {src_weights}")

    ckpt = torch.load(src_weights, map_location="cpu", weights_only=False)
    ckpt["selected_threshold"] = float(winner["selected_threshold"])
    ckpt["validation_metrics"] = winner_metrics
    ckpt["promoted_from"] = str(winner["weights_path"])
    PRODUCTION_MODEL_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, PRODUCTION_MODEL_WEIGHTS)

    max_diff = _verify_checkpoint_roundtrip(src_weights, PRODUCTION_MODEL_WEIGHTS, get_device("cpu"))

    # Update configs/model_config.json
    model_cfg = load_model_config()
    model_cfg["status"] = "trained_and_validated"
    model_cfg["model_name"] = winner_name
    model_cfg["selected_architecture"] = str(winner["architecture"])
    model_cfg["weights_path"] = "ml_model/weights/brain_mri_model.pth"
    model_cfg["flagging"]["selected_threshold"] = float(winner["selected_threshold"])
    model_cfg["validation_metrics"] = {
        "val_accuracy": winner_metrics["val_accuracy"],
        "macro_precision": winner_metrics["macro_precision"],
        "macro_recall": winner_metrics["macro_recall"],
        "macro_f1": winner_metrics["macro_f1"],
        "binary_roc_auc": winner_metrics.get("binary_roc_auc"),
        "tumor_sensitivity": winner_metrics["binary_flagging_selected"]["sensitivity"],
        "specificity": winner_metrics["binary_flagging_selected"]["specificity"],
        "false_negatives": winner_metrics["binary_flagging_selected"]["fn"],
        "false_positives": winner_metrics["binary_flagging_selected"]["fp"],
        "threshold_rationale": winner_metrics["threshold_rationale"],
        "split": "validation",
    }
    save_json(model_cfg, MODEL_CONFIG_PATH)

    # Generate reports/training_report.md from actual values
    _write_training_report(comparison_df, winner_name, rationale, val_data, hist_data, max_diff, plot_path)

    print(f"Comparison complete. Winner: {winner_name}")
    print(f"Promoted checkpoint: {PRODUCTION_MODEL_WEIGHTS} (roundtrip max_diff={max_diff:.2e})")
    print(f"Saved: {MODEL_COMPARISON_CSV}, {TRAINING_REPORT_MD}, {MODEL_CONFIG_PATH}")
    return {
        "winner": winner_name,
        "rationale": rationale,
        "roundtrip_max_diff": max_diff,
        "comparison_csv": str(MODEL_COMPARISON_CSV),
        "training_report_md": str(TRAINING_REPORT_MD),
    }


def _write_training_report(
    comparison_df: pd.DataFrame,
    winner_name: str,
    rationale: str,
    val_data: dict[str, Any],
    hist_data: dict[str, Any],
    roundtrip_max_diff: float,
    plot_path: Path,
) -> None:
    lines = [
        "# NeuroAssist AI — Training & Validation Report (Member 2)",
        "",
        f"**Report Date:** {date.today()}  ",
        "**Evaluation Split:** `dataset/splits/validation.csv` (820 images)  ",
        "**Held-out Test Split:** `dataset/splits/test.csv` (819 images) — **STRICTLY UNTOUCHED** for independent evaluation by Member 4.",
        "",
        "## 1. Selected Production Model",
        "",
        rationale,
        "",
        f"- **Promoted weights:** `ml_model/weights/brain_mri_model.pth`",
        f"- **Checkpoint round-trip verification (max abs logit diff):** `{roundtrip_max_diff:.2e}`",
        f"- **Updated config:** `configs/model_config.json`",
        "",
        "## 2. Validation Model Comparison",
        "",
        "| Model | Val Acc | Macro F1 | Sensitivity | Specificity | FN | FP | Threshold | Binary AUC | Size (MB) | Infer (ms/img) | Train Time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in comparison_df.itertuples():
        lines.append(
            f"| {r.model_name} | {r.val_accuracy:.4f} | {r.macro_f1:.4f} | "
            f"{r.tumor_sensitivity:.4f} | {r.specificity:.4f} | {int(r.false_negatives)} | {int(r.false_positives)} | "
            f"{r.selected_threshold:.2f} | {r.binary_roc_auc if r.binary_roc_auc is not None else 'N/A'} | "
            f"{r.model_size_mb:.2f} | {r.avg_inference_ms_per_image:.3f} | "
            f"{r.training_time_sec if r.training_time_sec is not None else 'N/A'} |"
        )

    lines.extend(
        [
            "",
            f"Comparison plot: `{plot_path.relative_to(PROJECT_ROOT).as_posix()}`",
            "",
            "## 3. Winning Model Class-Wise Validation Metrics",
            "",
            "| Class | Precision | Recall | F1-Score | Support |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for cls_name, stats in val_data[winner_name]["per_class"].items():
        lines.append(
            f"| {cls_name} | {stats['precision']:.4f} | {stats['recall']:.4f} | {stats['f1']:.4f} | {stats['support']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Flagging Threshold Selection",
            "",
            val_data[winner_name]["threshold_rationale"],
            "",
            "> Prediction scores are softmax outputs and must **not** be treated as calibrated clinical probabilities unless calibration has been performed and evaluated. Unflagged images must be reported as *'Not flagged by the model'*, never *'confirmed medically normal'*.",
            "",
            "## 5. Known Limitations",
            "",
            "- Dataset contains individual 2D MRI slices only (no 3D DICOM/NIfTI volumes or sequence metadata).",
            "- No patient identifiers exist; patient-independent evaluation cannot be guaranteed.",
            "- Detects only the four supported categories (`glioma`, `meningioma`, `notumor`, `pituitary`).",
            "- `No Tumor` does not exclude other neurological abnormalities.",
            "- Grad-CAM visualizes model attention only — it is not a verified tumor segmentation or boundary.",
            "- Not clinically validated; requires qualified radiologist review.",
            "- Held-out `dataset/splits/test.csv` evaluation will be performed independently by Member 4.",
            "",
        ]
    )
    TRAINING_REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    TRAINING_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run_comparison()
