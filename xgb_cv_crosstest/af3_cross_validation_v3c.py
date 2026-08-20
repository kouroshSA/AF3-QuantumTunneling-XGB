#!/usr/bin/env python3
"""
af3_cross_validation_v3c.py
---------------------------
Stratified K-fold cross-validation with out-of-fold (OOF) predictions for
AlphaFold3 interaction classification.

Key improvements over v3b:
  - Enhanced visualizations showing TP/FN/FP/TN breakdown by true label
  - Bar plot: color-coded by confusion matrix category (TP=green, FN=red, FP=orange, TN=blue)
  - Histogram: shows distribution split by TP/FN/FP/TN
  - Pie chart: side-by-side PRS and RRS prediction accuracy breakdown

Inherited from v3b:
  - FPR-controlled thresholding strategy (--threshold_strategy fpr)
  - --target_fpr argument for controlling false positive rate on RRS
  - Sanity logging showing empirical FPR and PRS pass rate

Usage:
  python af3_cross_validation_v3c.py \
    --input_csv combined_prs_rrs.csv \
    --output_dir ./cv_results \
    --threshold_strategy fpr --target_fpr 0.01

  Or with separate PRS/RRS files:
  python af3_cross_validation_v3c.py \
    --prs_csv PRS_data.csv \
    --rrs_csv RRS_data.csv \
    --output_dir ./cv_results \
    --threshold_strategy fpr --target_fpr 0.05
"""

import argparse
import json
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, accuracy_score,
    precision_recall_curve, precision_score, recall_score, confusion_matrix,
    roc_curve, auc, matthews_corrcoef
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV


# -------------------- Utilities --------------------

def get_numeric_feature_cols(df: pd.DataFrame, exclude_cols: list = None):
    """Return numeric feature columns (excluding specified columns)."""
    if exclude_cols is None:
        exclude_cols = ["Label", "Interaction"]
    return [c for c in df.columns if c not in exclude_cols and
            pd.api.types.is_numeric_dtype(df[c])]


def coerce_numeric(df: pd.DataFrame, cols: list):
    """Ensure all feature columns exist and are numeric."""
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def choose_threshold_f1(y_true: np.ndarray, prob: np.ndarray) -> float:
    """
    Choose threshold that maximizes F1 score on the given predictions.

    Fixed implementation (A1): correctly maps PR curve index to threshold array.
    precision_recall_curve returns:
      - prec: length = len(thr) + 1
      - rec:  length = len(thr) + 1
      - thr:  length = len(prec) - 1

    The last (prec[-1], rec[-1]) has no corresponding threshold.
    """
    # Handle degenerate cases
    if prob is None or len(prob) == 0 or np.all(~np.isfinite(prob)):
        return 0.5

    prec, rec, thr = precision_recall_curve(y_true, prob)

    # thr has length len(prec)-1. The last (prec[-1], rec[-1]) has no threshold.
    f1 = (2.0 * prec * rec) / (prec + rec + 1e-12)

    best_idx = int(np.nanargmax(f1))

    if len(thr) == 0:
        return 0.5

    # Map PR index -> threshold index
    # If best_idx == 0, that corresponds to a threshold above max(prob) (predict none positive).
    # In that case, choose the first real threshold.
    thr_idx = max(best_idx - 1, 0)
    thr_idx = min(thr_idx, len(thr) - 1)
    return float(thr[thr_idx])


def choose_threshold_youden(y_true: np.ndarray, prob: np.ndarray) -> float:
    """
    Choose threshold using Youden's J statistic (TPR - FPR).
    """
    # Handle degenerate cases
    if prob is None or len(prob) == 0 or np.all(~np.isfinite(prob)):
        return 0.5

    fpr, tpr, thr = roc_curve(y_true, prob)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    return float(thr[best_idx]) if len(thr) > 0 else 0.5


def choose_threshold_fpr(y_true: np.ndarray, prob: np.ndarray, target_fpr: float) -> float:
    """Choose threshold so ~target_fpr of negatives (label==0) are predicted positive.

    This is the RRS-anchored thresholding strategy for estimating PRS false positives.
    The threshold is set as the (1-target_fpr) quantile of negative class probabilities.
    """
    if prob is None or len(prob) == 0:
        return 0.5

    prob = np.asarray(prob, dtype=float)
    mask = np.isfinite(prob)
    prob = prob[mask]
    y_true = np.asarray(y_true)[mask]

    target_fpr = float(np.clip(target_fpr, 0.0, 1.0))

    neg_probs = prob[y_true == 0]
    if len(neg_probs) == 0:
        raise ValueError("No negative samples (label==0) available for FPR-based thresholding.")

    return float(np.quantile(neg_probs, 1.0 - target_fpr))


def fmt_mean_std(mean_val, std_val):
    """Format mean ± std, returning 'NA' if values are None."""
    if mean_val is None or std_val is None:
        return "NA"
    return f"{mean_val:.4f} ± {std_val:.4f}"


def save_command_md(args, out_path: Path):
    """Save the exact command used to run the script with explanations."""
    # Build the command string
    cmd_parts = ["python af3_cross_validation_v3c.py"]
    explanations = []

    # Input files
    if args.input_csv:
        cmd_parts.append(f"    --input_csv {args.input_csv}")
        explanations.append(("--input_csv", "Single CSV file containing both positive and negative samples with a Label column"))
    else:
        if args.prs_csv:
            cmd_parts.append(f"    --prs_csv {args.prs_csv}")
            explanations.append(("--prs_csv", "CSV file containing positive reference set (PRS) samples (Label=1)"))
        if args.rrs_csv:
            cmd_parts.append(f"    --rrs_csv {args.rrs_csv}")
            explanations.append(("--rrs_csv", "CSV file containing random reference set (RRS) samples (Label=0)"))

    # Output directory
    cmd_parts.append(f"    --output_dir {args.output_dir}")
    explanations.append(("--output_dir", "Directory where all output files will be saved"))

    # CV settings
    if args.n_folds != 5:
        cmd_parts.append(f"    --n_folds {args.n_folds}")
        explanations.append(("--n_folds", f"Number of cross-validation folds (default: 5)"))
    else:
        explanations.append(("--n_folds", f"Number of cross-validation folds [default: 5]"))

    if args.seed != 42:
        cmd_parts.append(f"    --seed {args.seed}")
        explanations.append(("--seed", f"Random seed for reproducibility (default: 42)"))
    else:
        explanations.append(("--seed", f"Random seed for reproducibility [default: 42]"))

    # Threshold settings
    cmd_parts.append(f"    --threshold_strategy {args.threshold_strategy}")
    threshold_explanations = {
        "f1": "Threshold that maximizes F1 score on OOF predictions",
        "youden": "Threshold that maximizes Youden's J statistic (TPR - FPR)",
        "fixed": "Use a fixed threshold value",
        "fpr": "Threshold that controls false positive rate on RRS"
    }
    explanations.append(("--threshold_strategy", threshold_explanations.get(args.threshold_strategy, "Threshold selection method")))

    if args.threshold_strategy == "fixed":
        cmd_parts.append(f"    --fixed_threshold {args.fixed_threshold}")
        explanations.append(("--fixed_threshold", "Fixed threshold value for classification"))

    if args.threshold_strategy == "fpr":
        cmd_parts.append(f"    --target_fpr {args.target_fpr}")
        explanations.append(("--target_fpr", f"Target false positive rate on RRS (only ~{args.target_fpr*100:.1f}% of RRS predicted positive)"))

    # Model hyperparameters (only if non-default)
    if args.n_estimators != 800:
        cmd_parts.append(f"    --n_estimators {args.n_estimators}")
        explanations.append(("--n_estimators", "Number of XGBoost trees"))
    if args.learning_rate != 0.05:
        cmd_parts.append(f"    --learning_rate {args.learning_rate}")
        explanations.append(("--learning_rate", "XGBoost learning rate"))
    if args.max_depth != 4:
        cmd_parts.append(f"    --max_depth {args.max_depth}")
        explanations.append(("--max_depth", "Maximum depth of XGBoost trees"))
    if args.subsample != 0.9:
        cmd_parts.append(f"    --subsample {args.subsample}")
        explanations.append(("--subsample", "Row subsampling ratio for XGBoost"))
    if args.colsample_bytree != 0.9:
        cmd_parts.append(f"    --colsample_bytree {args.colsample_bytree}")
        explanations.append(("--colsample_bytree", "Column subsampling ratio for XGBoost"))

    # Calibration
    if args.no_calibration:
        cmd_parts.append("    --no_calibration")
        explanations.append(("--no_calibration", "Disable probability calibration"))
    if args.min_calibration_samples != 200:
        cmd_parts.append(f"    --min_calibration_samples {args.min_calibration_samples}")
        explanations.append(("--min_calibration_samples", "Minimum samples per fold to enable calibration"))

    # OOF output
    if args.save_oof:
        cmd_parts.append("    --save_oof")
        explanations.append(("--save_oof", "Save out-of-fold predictions to CSV file"))
    if args.oof_out != "oof_predictions.csv":
        cmd_parts.append(f"    --oof_out {args.oof_out}")
        explanations.append(("--oof_out", "Filename for OOF predictions output"))

    # Build markdown content
    lines = [
        "# Command Used",
        "",
        "```bash",
        " \\\n".join(cmd_parts),
        "```",
        "",
        "## Option Explanations",
        "",
    ]

    for opt, explanation in explanations:
        lines.append(f"- **`{opt}`**: {explanation}")

    lines.extend([
        "",
        "## Default Values (not shown in command if unchanged)",
        "",
        "| Option | Default | Description |",
        "|--------|---------|-------------|",
        "| `--n_folds` | 5 | Number of cross-validation folds |",
        "| `--seed` | 42 | Random seed for reproducibility |",
        "| `--n_estimators` | 800 | Number of XGBoost trees |",
        "| `--learning_rate` | 0.05 | XGBoost learning rate |",
        "| `--max_depth` | 4 | Maximum tree depth |",
        "| `--subsample` | 0.9 | Row subsampling ratio |",
        "| `--colsample_bytree` | 0.9 | Column subsampling ratio |",
        "| `--min_calibration_samples` | 200 | Min samples for calibration |",
        "| `--fixed_threshold` | 0.5 | Threshold for fixed strategy |",
        "| `--target_fpr` | 0.01 | Target FPR for fpr strategy |",
    ])

    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def build_pipeline(feature_cols: list, seed: int,
                   n_estimators: int, learning_rate: float, max_depth: int,
                   subsample: float, colsample_bytree: float,
                   calibrate: bool = True):
    """Build an XGBoost pipeline with optional calibration."""
    pre = ColumnTransformer(
        transformers=[("num", SimpleImputer(strategy="median"), feature_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    base = XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        random_state=seed,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="auto",
    )
    if calibrate:
        # Use base_estimator for sklearn < 1.2, estimator for >= 1.2
        try:
            clf = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)
        except TypeError:
            clf = CalibratedClassifierCV(base_estimator=base, method="sigmoid", cv=3)
    else:
        clf = base
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    return pipe


# -------------------- Plotting --------------------

def save_roc_curve(y_true, prob, out_path: Path, title: str):
    """Save ROC curve plot."""
    fpr, tpr, _ = roc_curve(y_true, prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, linewidth=2, color="#0173B2", label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.5)
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_pr_curve(y_true, prob, out_path: Path, title: str):
    """Save Precision-Recall curve plot.

    Fixed (B1): Uses average_precision_score for AP label, not trapezoidal AUC.
    """
    prec, rec, _ = precision_recall_curve(y_true, prob)
    # Use true Average Precision (not trapezoidal area)
    ap = average_precision_score(y_true, prob)

    plt.figure(figsize=(6, 6))
    plt.plot(rec, prec, linewidth=2, color="#0173B2", label=f"AP = {ap:.3f}")
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(loc="lower left", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_predictions_histogram(prob, y_true, thr: float, out_path: Path, title: str):
    """Histogram of predicted probabilities by class."""
    plt.figure(figsize=(10, 6))

    pos_mask = y_true == 1
    neg_mask = y_true == 0

    plt.hist(prob[neg_mask], bins=30, alpha=0.7, color='#E69F00',
             label=f'Negatives (n={neg_mask.sum()})')
    plt.hist(prob[pos_mask], bins=30, alpha=0.7, color='#56B4E9',
             label=f'Positives (n={pos_mask.sum()})')
    plt.axvline(x=thr, color='#D55E00', linestyle='--', linewidth=2.5,
                label=f'Threshold = {thr:.3f}')
    plt.xlabel("Predicted Probability", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_fold_metrics_plot(fold_metrics: list, out_path: Path):
    """Bar plot of metrics across folds."""
    folds = [f["fold"] for f in fold_metrics]
    metrics_to_plot = ["roc_auc", "pr_auc", "f1", "accuracy", "precision", "recall"]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for ax, metric in zip(axes, metrics_to_plot):
        values = [f.get(metric) if f.get(metric) is not None else 0 for f in fold_metrics]
        ax.bar(folds, values, color='#0173B2')
        ax.set_xlabel("Fold", fontsize=10)
        ax.set_ylabel(metric.replace("_", " ").title(), fontsize=10)
        ax.set_title(f"{metric.replace('_', ' ').title()} by Fold", fontsize=12)
        ax.set_ylim(0, 1)
        valid_values = [v for v in values if v is not None and v > 0]
        if valid_values:
            ax.axhline(y=np.mean(valid_values), color='#D55E00', linestyle='--',
                       label=f'Mean = {np.mean(valid_values):.3f}')
            ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_predictions_bar(prob: np.ndarray, y_pred: np.ndarray, y_true: np.ndarray,
                         thr: float, out_path: Path, title: str):
    """Bar plot of predictions sorted by probability, with separate plots for PRS and RRS.

    Creates side-by-side bar plots:
    - Left: PRS (label=1) showing TP (green) vs FN (red)
    - Right: RRS (label=0) showing TN (blue) vs FP (orange)
    """
    from matplotlib.patches import Patch

    # Separate PRS and RRS
    prs_mask = y_true == 1
    rrs_mask = y_true == 0

    prs_prob = prob[prs_mask]
    prs_pred = y_pred[prs_mask]
    rrs_prob = prob[rrs_mask]
    rrs_pred = y_pred[rrs_mask]

    # Counts
    n_tp = int((prs_pred == 1).sum())
    n_fn = int((prs_pred == 0).sum())
    n_tn = int((rrs_pred == 0).sum())
    n_fp = int((rrs_pred == 1).sum())

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # --- PRS plot (left) ---
    prs_sorted_idx = np.argsort(prs_prob)[::-1]
    prs_sorted_prob = prs_prob[prs_sorted_idx]
    prs_sorted_pred = prs_pred[prs_sorted_idx]

    prs_colors = ['#009E73' if p == 1 else '#D55E00' for p in prs_sorted_pred]

    axes[0].bar(np.arange(len(prs_prob)), prs_sorted_prob, color=prs_colors, width=1.0, edgecolor='none')
    axes[0].axhline(y=thr, color='black', linestyle='--', linewidth=2.0)
    axes[0].set_xlabel("PRS samples (sorted by probability)", fontsize=11)
    axes[0].set_ylabel("P(Positive Interaction)", fontsize=11)
    axes[0].set_title(f"PRS (Label=1, n={len(prs_prob)})\nTP={n_tp} ({100*n_tp/len(prs_prob):.1f}%), FN={n_fn} ({100*n_fn/len(prs_prob):.1f}%)", fontsize=12)

    prs_legend = [
        Patch(facecolor='#009E73', label=f'TP: pred=1 (n={n_tp})'),
        Patch(facecolor='#D55E00', label=f'FN: pred=0 (n={n_fn})'),
        plt.Line2D([0], [0], color='black', linestyle='--', linewidth=2, label=f'Threshold = {thr:.3f}')
    ]
    axes[0].legend(handles=prs_legend, loc='upper right', fontsize=10)

    # --- RRS plot (right) ---
    rrs_sorted_idx = np.argsort(rrs_prob)[::-1]
    rrs_sorted_prob = rrs_prob[rrs_sorted_idx]
    rrs_sorted_pred = rrs_pred[rrs_sorted_idx]

    rrs_colors = ['#E69F00' if p == 1 else '#56B4E9' for p in rrs_sorted_pred]

    axes[1].bar(np.arange(len(rrs_prob)), rrs_sorted_prob, color=rrs_colors, width=1.0, edgecolor='none')
    axes[1].axhline(y=thr, color='black', linestyle='--', linewidth=2.0)
    axes[1].set_xlabel("RRS samples (sorted by probability)", fontsize=11)
    axes[1].set_ylabel("P(Positive Interaction)", fontsize=11)
    axes[1].set_title(f"RRS (Label=0, n={len(rrs_prob)})\nTN={n_tn} ({100*n_tn/len(rrs_prob):.1f}%), FP={n_fp} ({100*n_fp/len(rrs_prob):.1f}%)", fontsize=12)

    rrs_legend = [
        Patch(facecolor='#56B4E9', label=f'TN: pred=0 (n={n_tn})'),
        Patch(facecolor='#E69F00', label=f'FP: pred=1 (n={n_fp})'),
        plt.Line2D([0], [0], color='black', linestyle='--', linewidth=2, label=f'Threshold = {thr:.3f}')
    ]
    axes[1].legend(handles=rrs_legend, loc='upper right', fontsize=10)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_predictions_histogram_by_pred(prob: np.ndarray, y_pred: np.ndarray, y_true: np.ndarray,
                                        thr: float, out_path: Path, title: str):
    """Histogram of predicted probabilities with separate plots for PRS and RRS.

    Creates side-by-side histograms:
    - Left: PRS (label=1) showing TP (green) vs FN (red)
    - Right: RRS (label=0) showing TN (blue) vs FP (orange)
    """
    # Separate PRS and RRS
    prs_mask = y_true == 1
    rrs_mask = y_true == 0

    prs_prob = prob[prs_mask]
    prs_pred = y_pred[prs_mask]
    rrs_prob = prob[rrs_mask]
    rrs_pred = y_pred[rrs_mask]

    # Counts
    n_tp = int((prs_pred == 1).sum())
    n_fn = int((prs_pred == 0).sum())
    n_tn = int((rrs_pred == 0).sum())
    n_fp = int((rrs_pred == 1).sum())

    # Get common bin range for both plots
    all_prob = np.concatenate([prs_prob, rrs_prob])
    bin_range = (all_prob.min(), all_prob.max())
    bins = 30

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- PRS histogram (left) ---
    tp_probs = prs_prob[prs_pred == 1]
    fn_probs = prs_prob[prs_pred == 0]

    if len(fn_probs) > 0:
        axes[0].hist(fn_probs, bins=bins, range=bin_range, alpha=0.7, color='#D55E00',
                     label=f'FN: pred=0 (n={n_fn})')
    if len(tp_probs) > 0:
        axes[0].hist(tp_probs, bins=bins, range=bin_range, alpha=0.7, color='#009E73',
                     label=f'TP: pred=1 (n={n_tp})')

    axes[0].axvline(x=thr, color='black', linestyle='--', linewidth=2.5,
                    label=f'Threshold = {thr:.3f}')
    axes[0].set_xlabel("Predicted Probability", fontsize=11)
    axes[0].set_ylabel("Count", fontsize=11)
    axes[0].set_title(f"PRS (Label=1, n={len(prs_prob)})\nTP={n_tp} ({100*n_tp/len(prs_prob):.1f}%), FN={n_fn} ({100*n_fn/len(prs_prob):.1f}%)", fontsize=12)
    axes[0].legend(fontsize=10)

    # --- RRS histogram (right) ---
    tn_probs = rrs_prob[rrs_pred == 0]
    fp_probs = rrs_prob[rrs_pred == 1]

    if len(fp_probs) > 0:
        axes[1].hist(fp_probs, bins=bins, range=bin_range, alpha=0.7, color='#E69F00',
                     label=f'FP: pred=1 (n={n_fp})')
    if len(tn_probs) > 0:
        axes[1].hist(tn_probs, bins=bins, range=bin_range, alpha=0.7, color='#56B4E9',
                     label=f'TN: pred=0 (n={n_tn})')

    axes[1].axvline(x=thr, color='black', linestyle='--', linewidth=2.5,
                    label=f'Threshold = {thr:.3f}')
    axes[1].set_xlabel("Predicted Probability", fontsize=11)
    axes[1].set_ylabel("Count", fontsize=11)
    axes[1].set_title(f"RRS (Label=0, n={len(rrs_prob)})\nTN={n_tn} ({100*n_tn/len(rrs_prob):.1f}%), FP={n_fp} ({100*n_fp/len(rrs_prob):.1f}%)", fontsize=12)
    axes[1].legend(fontsize=10)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_predictions_pie(y_pred: np.ndarray, y_true: np.ndarray, out_path: Path, title: str):
    """Pie chart showing TP/FN/FP/TN breakdown by true label and prediction."""
    # Compute confusion matrix categories
    tp_mask = (y_true == 1) & (y_pred == 1)
    fn_mask = (y_true == 1) & (y_pred == 0)
    fp_mask = (y_true == 0) & (y_pred == 1)
    tn_mask = (y_true == 0) & (y_pred == 0)

    n_tp = int(tp_mask.sum())
    n_fn = int(fn_mask.sum())
    n_fp = int(fp_mask.sum())
    n_tn = int(tn_mask.sum())
    total = len(y_pred)
    n_prs = n_tp + n_fn
    n_rrs = n_fp + n_tn

    # Create two pie charts side by side: PRS breakdown and RRS breakdown
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    # PRS pie (label=1): TP vs FN
    prs_sizes = [n_tp, n_fn]
    prs_labels = [f'TP (pred=1)\nn={n_tp}\n({100*n_tp/n_prs:.1f}%)',
                  f'FN (pred=0)\nn={n_fn}\n({100*n_fn/n_prs:.1f}%)']
    prs_colors = ['#009E73', '#D55E00']  # Green for TP, Red for FN

    axes[0].pie(prs_sizes, labels=prs_labels, colors=prs_colors,
                autopct='', startangle=90, explode=(0.02, 0.02),
                textprops={'fontsize': 11})
    axes[0].set_title(f'PRS (Label=1, n={n_prs})\nHow many predicted correctly?', fontsize=13)

    # RRS pie (label=0): TN vs FP
    rrs_sizes = [n_tn, n_fp]
    rrs_labels = [f'TN (pred=0)\nn={n_tn}\n({100*n_tn/n_rrs:.1f}%)',
                  f'FP (pred=1)\nn={n_fp}\n({100*n_fp/n_rrs:.1f}%)']
    rrs_colors = ['#56B4E9', '#E69F00']  # Blue for TN, Orange for FP

    axes[1].pie(rrs_sizes, labels=rrs_labels, colors=rrs_colors,
                autopct='', startangle=90, explode=(0.02, 0.02),
                textprops={'fontsize': 11})
    axes[1].set_title(f'RRS (Label=0, n={n_rrs})\nHow many predicted correctly?', fontsize=13)

    fig.suptitle(f"{title}\nTotal: {total} samples | Accuracy: {100*(n_tp+n_tn)/total:.1f}%", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


# -------------------- Main Cross-Validation --------------------

def main():
    ap = argparse.ArgumentParser(
        description="Stratified K-fold CV with OOF predictions for AF3 interaction classification.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using a single combined CSV with Label column:
  python af3_cross_validation_v3b.py --input_csv combined.csv --output_dir ./results

  # Using separate PRS (Label=1) and RRS (Label=0) files:
  python af3_cross_validation_v3b.py --prs_csv prs.csv --rrs_csv rrs.csv --output_dir ./results

  # With FPR-controlled thresholding (strict, 1% FPR on RRS):
  python af3_cross_validation_v3b.py --input_csv data.csv --output_dir ./results \\
      --threshold_strategy fpr --target_fpr 0.01 --save_oof

  # With FPR-controlled thresholding (moderate, 5% FPR on RRS):
  python af3_cross_validation_v3b.py --prs_csv prs.csv --rrs_csv rrs.csv --output_dir ./results \\
      --threshold_strategy fpr --target_fpr 0.05 --save_oof
"""
    )

    # Input options
    input_group = ap.add_mutually_exclusive_group(required=False)
    input_group.add_argument("--input_csv", type=str,
                             help="Single CSV with Label column (0=negative, 1=positive)")
    ap.add_argument("--prs_csv", type=str,
                    help="PRS CSV with Label=1 (positives)")
    ap.add_argument("--rrs_csv", type=str,
                    help="RRS CSV with Label=0 (negatives)")

    ap.add_argument("--output_dir", type=str, required=True,
                    help="Output directory")
    ap.add_argument("--n_folds", type=int, default=5,
                    help="Number of folds (default: 5)")
    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed for reproducibility (default: 42)")

    # Model hyperparameters
    ap.add_argument("--n_estimators", type=int, default=800)
    ap.add_argument("--learning_rate", type=float, default=0.05)
    ap.add_argument("--max_depth", type=int, default=4)
    ap.add_argument("--subsample", type=float, default=0.9)
    ap.add_argument("--colsample_bytree", type=float, default=0.9)

    # Threshold and calibration
    ap.add_argument("--threshold_strategy", type=str, default="f1",
                    choices=["f1", "youden", "fixed", "fpr"],
                    help="Threshold strategy: f1 (maximize F1), youden (Youden's J), fixed (0.5), fpr (FPR-controlled)")
    ap.add_argument("--fixed_threshold", type=float, default=0.5,
                    help="Threshold value when using --threshold_strategy fixed")
    ap.add_argument("--target_fpr", type=float, default=0.01,
                    help="Allowed false positive rate on RRS (label==0). Used when --threshold_strategy fpr. (default: 0.01)")
    ap.add_argument("--no_calibration", action="store_true",
                    help="Disable probability calibration (useful for small folds)")
    ap.add_argument("--min_calibration_samples", type=int, default=200,
                    help="Minimum training samples per fold for calibration (default: 200)")

    # OOF output
    ap.add_argument("--save_oof", action="store_true",
                    help="Save OOF predictions to CSV")
    ap.add_argument("--oof_out", type=str, default="oof_predictions.csv",
                    help="Output file for OOF predictions (default: oof_predictions.csv)")

    args = ap.parse_args()

    # Validate input arguments
    if args.input_csv is None and (args.prs_csv is None or args.rrs_csv is None):
        ap.error("Either --input_csv OR both --prs_csv and --rrs_csv must be provided")

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Set seeds for reproducibility
    seed = args.seed
    np.random.seed(seed)
    random.seed(seed)

    # Load data
    print("Loading data...", file=sys.stderr)

    if args.input_csv:
        # Single combined file
        df = pd.read_csv(args.input_csv)
        if "Label" not in df.columns:
            raise ValueError("Input CSV must have a 'Label' column (0=negative, 1=positive)")
        print(f"  Loaded {len(df)} samples from {args.input_csv}", file=sys.stderr)
    else:
        # Separate PRS and RRS files
        prs_df = pd.read_csv(args.prs_csv)
        rrs_df = pd.read_csv(args.rrs_csv)

        # Ensure Label column exists
        if "Label" not in prs_df.columns:
            prs_df["Label"] = 1
        if "Label" not in rrs_df.columns:
            rrs_df["Label"] = 0

        print(f"  PRS (positives): {len(prs_df)} samples", file=sys.stderr)
        print(f"  RRS (negatives): {len(rrs_df)} samples", file=sys.stderr)

        # Combine into single dataframe
        df = pd.concat([prs_df, rrs_df], axis=0, ignore_index=True)

    # Extract labels
    y = df["Label"].values.astype(int)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    print(f"  Total: {len(df)} samples ({n_pos} positive, {n_neg} negative)", file=sys.stderr)

    # Sanity check: both classes present (A2)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Need both classes present. Got n_pos={n_pos}, n_neg={n_neg}")

    # Validate n_folds against minority class count (A2)
    min_class = min(n_pos, n_neg)
    if args.n_folds > min_class:
        raise ValueError(
            f"--n_folds={args.n_folds} is too large for the minority class count "
            f"(min(n_pos,n_neg)={min_class}). Reduce n_folds or add more data."
        )

    # Get pair identifiers
    if "Interaction" in df.columns:
        pair_ids = df["Interaction"].values
    else:
        pair_ids = np.array([f"pair_{i}" for i in range(len(df))])

    # Get feature columns (renamed from numeric_cols for clarity - C3)
    feat_cols = get_numeric_feature_cols(df)
    print(f"  Using {len(feat_cols)} numeric features", file=sys.stderr)

    # Coerce to numeric and prepare feature matrix
    df = coerce_numeric(df, feat_cols)
    X = df[feat_cols].values.astype(np.float64)  # Ensure float dtype for np.isfinite

    # Sanity checks
    assert X.shape[0] == len(y) == len(pair_ids), "Mismatch in dataset sizes"

    # Check for NaN/Inf in features (C5)
    if not np.isfinite(X).all():
        n_nan = np.sum(~np.isfinite(X))
        print(f"  Warning: {n_nan} non-finite values in features (will be imputed)", file=sys.stderr)

    # -------------------- Stratified K-Fold CV --------------------
    n_folds = args.n_folds

    print(f"\nStarting {n_folds}-fold stratified cross-validation...", file=sys.stderr)
    print("=" * 60, file=sys.stderr)

    # Initialize OOF storage
    oof_prob = np.full(shape=(len(y),), fill_value=np.nan, dtype=float)
    fold_id = np.full(shape=(len(y),), fill_value=-1, dtype=int)
    fold_metrics = []

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        print(f"\nFold {fold}/{n_folds}", file=sys.stderr)
        print("-" * 40, file=sys.stderr)

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        n_train_pos = np.sum(y_train == 1)
        n_train_neg = np.sum(y_train == 0)
        n_test_pos = np.sum(y_test == 1)
        n_test_neg = np.sum(y_test == 0)

        print(f"  Train: {len(train_idx)} samples ({n_train_pos} pos, {n_train_neg} neg)",
              file=sys.stderr)
        print(f"  Test:  {len(test_idx)} samples ({n_test_pos} pos, {n_test_neg} neg)",
              file=sys.stderr)

        # Determine calibration setting (C1: auto-disable for small folds)
        calibrate = not args.no_calibration
        if calibrate and len(train_idx) < args.min_calibration_samples:
            print(f"  Warning: disabling calibration (train size {len(train_idx)} < {args.min_calibration_samples})",
                  file=sys.stderr)
            calibrate = False

        # Build and train model
        pipe = build_pipeline(
            feat_cols, seed,
            args.n_estimators, args.learning_rate, args.max_depth,
            args.subsample, args.colsample_bytree,
            calibrate=calibrate
        )

        # Convert to DataFrame for pipeline
        X_train_df = pd.DataFrame(X_train, columns=feat_cols)
        X_test_df = pd.DataFrame(X_test, columns=feat_cols)

        pipe.fit(X_train_df, y_train)

        # Predict on held-out test set (OOF predictions)
        prob_test = pipe.predict_proba(X_test_df)[:, 1]

        # Store OOF probabilities
        oof_prob[test_idx] = prob_test
        fold_id[test_idx] = fold

        # Compute fold metrics on held-out data
        try:
            roc = roc_auc_score(y_test, prob_test)
        except ValueError:
            roc = None
        try:
            pr = average_precision_score(y_test, prob_test)
        except ValueError:
            pr = None

        # Use threshold=0.5 for per-fold F1 (actual threshold computed later on OOF)
        pred_test_05 = (prob_test >= 0.5).astype(int)
        f1_05 = f1_score(y_test, pred_test_05)
        acc_05 = accuracy_score(y_test, pred_test_05)
        prec_05 = precision_score(y_test, pred_test_05, zero_division=0)
        rec_05 = recall_score(y_test, pred_test_05, zero_division=0)

        fold_result = {
            "fold": fold,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "n_train_pos": int(n_train_pos),
            "n_train_neg": int(n_train_neg),
            "n_test_pos": int(n_test_pos),
            "n_test_neg": int(n_test_neg),
            "calibration_used": calibrate,
            "roc_auc": float(roc) if roc is not None else None,
            "pr_auc": float(pr) if pr is not None else None,
            "f1": float(f1_05),
            "accuracy": float(acc_05),
            "precision": float(prec_05),
            "recall": float(rec_05),
        }
        fold_metrics.append(fold_result)

        roc_str = f"{roc:.4f}" if roc is not None else "NA"
        pr_str = f"{pr:.4f}" if pr is not None else "NA"
        print(f"  Held-out ROC-AUC: {roc_str}, PR-AUC: {pr_str}", file=sys.stderr)

        # Save fold-specific model
        joblib.dump({
            "pipeline": pipe,
            "feature_cols": feat_cols,
            "fold": fold,
            "calibration_used": calibrate,
        }, outdir / f"model_fold{fold}.joblib")

    # -------------------- Post-CV Analysis --------------------
    print("\n" + "=" * 60, file=sys.stderr)
    print("Cross-validation complete. Computing OOF metrics...", file=sys.stderr)

    # Sanity check: all samples have OOF predictions
    assert np.isfinite(oof_prob).all(), "Some samples missing OOF predictions"

    # Choose threshold using ONLY OOF predictions
    if args.threshold_strategy == "f1":
        best_thr = choose_threshold_f1(y, oof_prob)
        print(f"  Threshold strategy: F1-optimal on OOF", file=sys.stderr)
    elif args.threshold_strategy == "youden":
        best_thr = choose_threshold_youden(y, oof_prob)
        print(f"  Threshold strategy: Youden's J on OOF", file=sys.stderr)
    elif args.threshold_strategy == "fpr":
        best_thr = choose_threshold_fpr(y, oof_prob, args.target_fpr)
        print(f"  Threshold strategy: FPR-controlled (target={args.target_fpr:.4f})", file=sys.stderr)
    else:  # fixed
        best_thr = args.fixed_threshold
        print(f"  Threshold strategy: Fixed at {best_thr}", file=sys.stderr)

    # Sanity logging for threshold selection
    neg_rate = float(np.mean(oof_prob[y == 0] >= best_thr))
    pos_rate = float(np.mean(oof_prob[y == 1] >= best_thr))

    print(f"  Selected threshold ({args.threshold_strategy}) = {best_thr:.6f}", file=sys.stderr)
    if args.threshold_strategy == "fpr":
        print(f"  Empirical FPR on RRS = {neg_rate:.4f} (target {args.target_fpr:.4f})", file=sys.stderr)
    else:
        print(f"  Empirical FPR on RRS = {neg_rate:.4f}", file=sys.stderr)
    print(f"  PRS pass rate = {pos_rate:.4f}", file=sys.stderr)

    # Compute final predictions and metrics on OOF
    y_pred = (oof_prob >= best_thr).astype(int)

    oof_roc_auc = roc_auc_score(y, oof_prob)
    oof_pr_auc = average_precision_score(y, oof_prob)
    oof_f1 = f1_score(y, y_pred)
    oof_accuracy = accuracy_score(y, y_pred)
    oof_precision = precision_score(y, y_pred, zero_division=0)
    oof_recall = recall_score(y, y_pred, zero_division=0)
    oof_mcc = matthews_corrcoef(y, y_pred)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()

    print(f"\n=== OOF CROSS-VALIDATION RESULTS ===", file=sys.stderr)
    print(f"  ROC-AUC:   {oof_roc_auc:.4f}", file=sys.stderr)
    print(f"  PR-AUC:    {oof_pr_auc:.4f}", file=sys.stderr)
    print(f"  F1:        {oof_f1:.4f}", file=sys.stderr)
    print(f"  Accuracy:  {oof_accuracy:.4f}", file=sys.stderr)
    print(f"  Precision: {oof_precision:.4f}", file=sys.stderr)
    print(f"  Recall:    {oof_recall:.4f}", file=sys.stderr)
    print(f"  MCC:       {oof_mcc:.4f}", file=sys.stderr)
    print(f"  Confusion: TP={tp}, FP={fp}, TN={tn}, FN={fn}", file=sys.stderr)

    # Aggregate fold metrics
    fold_roc_aucs = [f["roc_auc"] for f in fold_metrics if f["roc_auc"] is not None]
    fold_pr_aucs = [f["pr_auc"] for f in fold_metrics if f["pr_auc"] is not None]
    fold_f1s = [f["f1"] for f in fold_metrics]

    agg_metrics = {
        "n_samples": len(y),
        "n_positive": int(n_pos),
        "n_negative": int(n_neg),
        "n_folds": n_folds,
        "seed": seed,
        "threshold_strategy": args.threshold_strategy,
        "threshold": float(best_thr),
        "target_fpr": args.target_fpr if args.threshold_strategy == "fpr" else None,
        "empirical_fpr_rrs": float(neg_rate),
        "prs_pass_rate": float(pos_rate),
        # OOF metrics (final)
        "oof_roc_auc": float(oof_roc_auc),
        "oof_pr_auc": float(oof_pr_auc),
        "oof_f1": float(oof_f1),
        "oof_accuracy": float(oof_accuracy),
        "oof_precision": float(oof_precision),
        "oof_recall": float(oof_recall),
        "oof_mcc": float(oof_mcc),
        "oof_tp": int(tp),
        "oof_fp": int(fp),
        "oof_tn": int(tn),
        "oof_fn": int(fn),
        # Per-fold aggregates
        "fold_roc_auc_mean": float(np.mean(fold_roc_aucs)) if fold_roc_aucs else None,
        "fold_roc_auc_std": float(np.std(fold_roc_aucs)) if fold_roc_aucs else None,
        "fold_pr_auc_mean": float(np.mean(fold_pr_aucs)) if fold_pr_aucs else None,
        "fold_pr_auc_std": float(np.std(fold_pr_aucs)) if fold_pr_aucs else None,
        "fold_f1_mean": float(np.mean(fold_f1s)) if fold_f1s else None,
        "fold_f1_std": float(np.std(fold_f1s)) if fold_f1s else None,
    }

    # -------------------- Save Outputs --------------------
    print("\nSaving outputs...", file=sys.stderr)

    # 0. Command documentation
    save_command_md(args, outdir / "command.md")

    # 1. Fold metrics JSON
    with open(outdir / "fold_metrics.json", "w") as f:
        json.dump({"folds": fold_metrics, "aggregate": agg_metrics}, f, indent=2)

    # 2. OOF predictions
    if args.save_oof:
        oof_df = pd.DataFrame({
            "pair": pair_ids,
            "label": y,
            "oof_prob": oof_prob,
            "oof_pred": y_pred,
            "fold": fold_id
        })
        oof_path = outdir / args.oof_out
        oof_df.to_csv(oof_path, index=False)
        print(f"  Saved OOF predictions to {oof_path}", file=sys.stderr)

    # 3. Visualizations
    save_roc_curve(y, oof_prob, outdir / "oof_roc_curve.png",
                   f"OOF ROC Curve (AUC = {oof_roc_auc:.3f})")

    save_pr_curve(y, oof_prob, outdir / "oof_pr_curve.png",
                  f"OOF Precision-Recall Curve (AP = {oof_pr_auc:.3f})")

    save_predictions_histogram(oof_prob, y, best_thr, outdir / "oof_predictions_histogram.png",
                               "OOF Probability Distribution by True Class")

    save_fold_metrics_plot(fold_metrics, outdir / "fold_metrics_comparison.png")

    # New prediction-based plots (showing TP/FN/FP/TN breakdown)
    save_predictions_bar(oof_prob, y_pred, y, best_thr, outdir / "oof_predictions_bar.png",
                         "Cross-Validation Predictions (sorted by probability)")

    save_predictions_histogram_by_pred(oof_prob, y_pred, y, best_thr,
                                        outdir / "oof_predictions_histogram_by_pred.png",
                                        "Distribution of Cross-Validation Probabilities")

    save_predictions_pie(y_pred, y, outdir / "oof_predictions_pie.png",
                         "Cross-Validation Prediction Breakdown")

    # 4. Summary text (A3: robust formatting with fmt_mean_std)
    fpr_info = ""
    if args.threshold_strategy == "fpr":
        fpr_info = f" (target FPR: {args.target_fpr:.4f})"

    summary_lines = [
        "=" * 60,
        "STRATIFIED K-FOLD CROSS-VALIDATION SUMMARY (v3b)",
        "=" * 60,
        "",
        "Configuration:",
        f"  Samples: {len(y)} ({n_pos} positive, {n_neg} negative)",
        f"  Folds: {n_folds}",
        f"  Seed: {seed}",
        f"  Threshold strategy: {args.threshold_strategy}{fpr_info}",
        f"  Selected threshold: {best_thr:.6f}",
        f"  Calibration: {'disabled' if args.no_calibration else f'enabled (min {args.min_calibration_samples} samples)'}",
        "",
        "Threshold Analysis:",
        f"  Empirical FPR on RRS (negatives): {neg_rate:.4f}",
        f"  PRS pass rate (positives above threshold): {pos_rate:.4f}",
        "",
        "OOF Metrics (computed on held-out predictions only):",
        f"  ROC-AUC:   {oof_roc_auc:.4f}",
        f"  PR-AUC:    {oof_pr_auc:.4f}",
        f"  F1:        {oof_f1:.4f}",
        f"  Accuracy:  {oof_accuracy:.4f}",
        f"  Precision: {oof_precision:.4f}",
        f"  Recall:    {oof_recall:.4f}",
        f"  MCC:       {oof_mcc:.4f}",
        "",
        f"Confusion Matrix:",
        f"  TP={tp}, FP={fp}, TN={tn}, FN={fn}",
        "",
        "Per-Fold Metrics (mean ± std):",
        f"  ROC-AUC: {fmt_mean_std(agg_metrics['fold_roc_auc_mean'], agg_metrics['fold_roc_auc_std'])}",
        f"  PR-AUC:  {fmt_mean_std(agg_metrics['fold_pr_auc_mean'], agg_metrics['fold_pr_auc_std'])}",
        f"  F1:      {fmt_mean_std(agg_metrics['fold_f1_mean'], agg_metrics['fold_f1_std'])}",
        "",
        "=" * 60,
    ]

    summary_text = "\n".join(summary_lines)
    print("\n" + summary_text, file=sys.stderr)

    with open(outdir / "cv_summary.txt", "w") as f:
        f.write(summary_text)

    print(f"\nDone. Outputs written to: {outdir}", file=sys.stderr)


if __name__ == "__main__":
    main()
