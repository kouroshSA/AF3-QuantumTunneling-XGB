#!/usr/bin/env python3
"""
af2-3_pair_classifier.py  (Enhanced with predictions bar graph visualization - single continuous plot)
-----------------------------------------------------------------------------------
Train an AF2-multimer pair classifier on labeled PRS/RRS tables and score an unlabeled prediction set.

Highlights
 - Cross-validated (OOF) metrics & curves (calibrated)
 - Optimistic (train-on-all) metrics & curves
 - Flexible features: intersection/union of numeric columns
 - Permutation importance (model-agnostic)
 - Optional SHAP global attributions (--shap)
 - Optional early stopping for final model (--early_stopping; not used inside CV)
 - Traceable outputs with RowIDs
 - Predictions bar graph showing probabilities ranked high-to-low with threshold line (single continuous plot)
 - summary.md includes: command, sizes, threshold, OOF metrics, Train metrics, file list, glossary

Practical defaults (overridable via CLI)
  n_estimators=800, learning_rate=0.05,
  max_depth=4, subsample=0.9, colsample_bytree=0.9,
  early_stopping_rounds=30 (if --early_stopping)

Usage
  python af2-3_pair_classifier.py \
    --prs_csv MED4_PRS_interaction_summary.csv \
    --rrs_csv MED4_RRS_interaction_summary.csv \
    --pred_csv MED4_3M_p99_not-shared_w_Y2H_interaction_summary.csv \
    --output_dir ./af2_cls_out \
    --feature_mode intersection \
    --shap \
    --early_stopping
"""

import argparse, json, sys
from pathlib import Path

import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, accuracy_score,
    precision_recall_curve, roc_curve
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt


# -------------------- IO & Feature Utilities --------------------

def read_training(prs_csv: str = None, rrs_csv: str = None, train_csv: str = None):
    """
    Returns: (train_df, prs_df, rrs_df)
    If train_csv is given, prs_df and rrs_df are None.
    """
    if train_csv:
        df = pd.read_csv(train_csv)
        if "Label" not in df.columns:
            raise ValueError("train_csv must include a binary 'Label' column.")
        return df, None, None
    if not (prs_csv and rrs_csv):
        raise ValueError("Provide either --train_csv OR both --prs_csv and --rrs_csv.")
    prs = pd.read_csv(prs_csv)
    rrs = pd.read_csv(rrs_csv)
    if "Label" not in prs.columns or "Label" not in rrs.columns:
        raise ValueError("PRS/RRS must include a 'Label' column (1=PRS, 0=RRS).")
    train_df = pd.concat([prs, rrs], ignore_index=True)
    return train_df, prs, rrs


def numeric_cols(df: pd.DataFrame, label_col: str = "Label") -> list:
    cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if label_col in cols:
        cols.remove(label_col)
    return cols


def compute_feature_cols(train_df, prs_df, rrs_df, feature_mode: str, label_col: str = "Label") -> list:
    """
    If prs/rrs provided: compute intersection or union of numeric columns.
    If only train_df provided: use numeric columns from train_df.
    """
    if prs_df is not None and rrs_df is not None:
        prs_num = set(numeric_cols(prs_df, label_col))
        rrs_num = set(numeric_cols(rrs_df, label_col))
        if feature_mode == "union":
            cols = sorted(prs_num | rrs_num)
        else:
            cols = sorted(prs_num & rrs_num)
    else:
        cols = sorted(numeric_cols(train_df, label_col))
    return cols


def coerce_numeric(df: pd.DataFrame, cols: list):
    """Ensure all feature columns exist and are numeric (coerce; missing -> NaN)."""
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# -------------------- Modeling Helpers --------------------

def choose_threshold(y_true, prob, strategy="youden"):
    if strategy.startswith("fixed:"):
        try:
            return float(strategy.split(":", 1)[1])
        except Exception:
            return 0.5
    if strategy == "youden":
        # Youden's J: threshold maximizing TPR - FPR (balanced operating point).
        # NOTE: with very small N / weakly-separated classes this can be unstable;
        # pass --threshold_strategy f1 for the F1-optimal alternative.
        fpr, tpr, thr = roc_curve(y_true, prob)
        t = float(thr[int(np.argmax(tpr - fpr))])
        return t if np.isfinite(t) else 0.5
    # F1-optimal (--threshold_strategy f1)
    prec, rec, thr = precision_recall_curve(y_true, prob)
    thr = np.append(thr, 1.0)  # align lengths
    f1_vals = 2 * (prec * rec) / (prec + rec + 1e-9)
    idx = np.nanargmax(f1_vals)
    return float(thr[idx])


def build_pipeline_calibrated(numeric_cols, seed: int,
                              n_estimators: int, learning_rate: float, max_depth: int,
                              subsample: float, colsample_bytree: float):
    pre = ColumnTransformer(
        transformers=[("num", SimpleImputer(strategy="median"), numeric_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    base = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_lambda=1.0,
        reg_alpha=0.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
        tree_method="auto",
    )
    clf = CalibratedClassifierCV(base_estimator=base, method="sigmoid", cv=3)
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    return pipe


def build_pipeline_uncalibrated(numeric_cols, seed: int,
                                n_estimators: int, learning_rate: float, max_depth: int,
                                subsample: float, colsample_bytree: float):
    """Used for final model when --early_stopping is enabled (so we can pass eval_set)."""
    pre = ColumnTransformer(
        transformers=[("num", SimpleImputer(strategy="median"), numeric_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    xgb = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_lambda=1.0,
        reg_alpha=0.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
        tree_method="auto",
    )
    pipe = Pipeline([("pre", pre), ("xgb", xgb)])
    return pipe


def metrics_at_threshold(y_true, prob, thr: float):
    yhat = (prob >= thr).astype(int)
    return {"f1": float(f1_score(y_true, yhat)), "acc": float(accuracy_score(y_true, yhat))}


def save_curves(y, prob, outdir: Path, prefix: str, title: str):
    fpr, tpr, _ = roc_curve(y, prob)
    prec, rec, _ = precision_recall_curve(y, prob)
    # ROC
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, lw=2); plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title(f"ROC ({title})")
    plt.savefig(outdir / f"roc_{prefix}.png", dpi=200, bbox_inches="tight"); plt.close()
    # PR
    plt.figure(figsize=(5, 5))
    plt.plot(rec, prec, lw=2)
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"PR ({title})")
    plt.savefig(outdir / f"pr_{prefix}.png", dpi=200, bbox_inches="tight"); plt.close()


def save_predictions_bar_graph(pred_df: pd.DataFrame, threshold: float, outdir: Path):
    """
    Generate a bar graph of predictions:
    1. Y-axis: Pred_Prob
    2. X-axis: Interactions arranged from high to low Pred_Prob
    3. Horizontal line at Decision_Threshold
    4. Color bars based on prediction (green for positive, red for negative)
    Single continuous plot regardless of number of predictions.
    """
    # Sort by Pred_Prob descending
    pred_sorted = pred_df.sort_values('Pred_Prob', ascending=False).reset_index(drop=True)
    
    # Determine figure size based on number of predictions
    n_preds = len(pred_sorted)
    # Scale width with number of predictions, increase height for better Y-axis
    fig_width = max(14, min(80, n_preds * 0.35))  
    fig_height = 10  # Increased from 8 to 10 for better Y-axis visibility
    
    plt.figure(figsize=(fig_width, fig_height))
    
    # Create bar colors based on whether prediction exceeds threshold
    colors = ['green' if prob >= threshold else 'red' for prob in pred_sorted['Pred_Prob']]
    
    # Create bar plot
    x_positions = np.arange(len(pred_sorted))
    bars = plt.bar(x_positions, pred_sorted['Pred_Prob'], color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
    
    # Add horizontal threshold line with thicker line
    plt.axhline(y=threshold, color='blue', linestyle='--', linewidth=3, label=f'Decision Threshold = {threshold:.4f}')
    
    # Customize x-axis with larger fonts
    if 'Interaction' in pred_sorted.columns:
        # Use interaction names if available
        labels = pred_sorted['Interaction'].values
        # Rotate and show every nth label if too many
        if n_preds > 50:
            step = max(1, n_preds // 50)
            plt.xticks(x_positions[::step], labels[::step], rotation=90, ha='right', fontsize=11)
        elif n_preds > 30:
            plt.xticks(x_positions, labels, rotation=90, ha='right', fontsize=10)
        else:
            plt.xticks(x_positions, labels, rotation=90, ha='right', fontsize=12)
    else:
        # Use indices if no interaction names
        if n_preds > 50:
            step = max(1, n_preds // 50)
            plt.xticks(x_positions[::step], x_positions[::step], rotation=0, fontsize=11)
        else:
            plt.xticks(x_positions, x_positions, rotation=0, fontsize=12)
    
    # Increase font sizes for labels and title
    plt.xlabel('Interactions (sorted by prediction probability)', fontsize=16, fontweight='bold')
    plt.ylabel('Prediction Probability', fontsize=16, fontweight='bold')
    plt.title(f'Predicted Interaction Probabilities (n={n_preds})', fontsize=18, fontweight='bold')
    
    # Increase Y-axis tick label font size
    plt.yticks(fontsize=13)
    
    # Add legend with larger font
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', alpha=0.7, label=f'Positive prediction (n={(pred_sorted["Pred_Prob"] >= threshold).sum()})'),
        Patch(facecolor='red', alpha=0.7, label=f'Negative prediction (n={(pred_sorted["Pred_Prob"] < threshold).sum()})'),
        plt.Line2D([0], [0], color='blue', linestyle='--', linewidth=3, label=f'Threshold = {threshold:.4f}')
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=14)
    
    # Add grid for better readability with stronger lines
    plt.grid(True, axis='y', alpha=0.4, linestyle=':', linewidth=1.2)
    
    # Set y-axis limits with slightly more space at top
    plt.ylim(-0.02, 1.08)
    
    # Adjust layout to prevent label cutoff
    plt.tight_layout()
    
    # Save the figure with higher DPI for better quality
    output_path = outdir / "predictions_bar_graph.png"
    plt.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close()


def permutation_importance_df(pipe: Pipeline, X: pd.DataFrame, y: np.ndarray, feature_cols: list, out_csv: Path):
    try:
        r = permutation_importance(pipe, X, y, n_repeats=15, random_state=0, scoring="roc_auc")
        imp = pd.DataFrame({
            "feature": feature_cols,
            "importance_mean": r.importances_mean,
            "importance_std": r.importances_std,
        }).sort_values("importance_mean", ascending=False)
        imp.to_csv(out_csv, index=False)
        # Plot top-20
        top = imp.head(20)[::-1]
        plt.figure(figsize=(6, 6))
        plt.barh(top["feature"], top["importance_mean"])
        plt.xlabel("Permutation importance (ΔAUC)"); plt.tight_layout()
        plt.savefig(out_csv.with_suffix(".png"), dpi=200, bbox_inches="tight"); plt.close()
    except Exception:
        pd.DataFrame({"feature": feature_cols}).to_csv(out_csv, index=False)


# -------------------- Cross-Validation (Calibrated) --------------------

def cv_evaluate_with_assignments(
    X: pd.DataFrame,
    y: np.ndarray,
    numeric_cols: list,
    n_splits: int,
    seed: int,
    threshold_strategy: str,
    outdir: Path,
    n_estimators: int, learning_rate: float, max_depth: int,
    subsample: float, colsample_bytree: float,
):
    """Return metrics dict + per-row OOF prob, per-row fold assignment, per-row fold threshold."""
    pipe = build_pipeline_calibrated(
        numeric_cols, seed,
        n_estimators, learning_rate, max_depth, subsample, colsample_bytree
    )
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    n = len(y)
    oof_prob = np.full(n, np.nan, dtype=float)
    fold_of_row = np.full(n, -1, dtype=int)
    thr_of_row = np.full(n, np.nan, dtype=float)

    folds_metrics = []
    for fold, (tri, vai) in enumerate(skf.split(X, y), 1):
        Xtr, Xva = X.iloc[tri], X.iloc[vai]
        ytr, yva = y[tri], y[vai]
        pipe.fit(Xtr, ytr)  # calibrated CV fit (no early stopping)
        prob_va = pipe.predict_proba(Xva)[:, 1]
        thr = choose_threshold(yva, prob_va, strategy=threshold_strategy)

        oof_prob[vai] = prob_va
        fold_of_row[vai] = fold
        thr_of_row[vai] = thr

        roc = roc_auc_score(yva, prob_va)
        pr = average_precision_score(yva, prob_va)
        m = metrics_at_threshold(yva, prob_va, thr)
        folds_metrics.append({"fold": fold, "roc_auc": roc, "pr_auc": pr, "thr": thr, **m})

    agg = {
        "roc_auc_mean": float(np.mean([f["roc_auc"] for f in folds_metrics])),
        "roc_auc_std": float(np.std([f["roc_auc"] for f in folds_metrics])),
        "pr_auc_mean": float(np.mean([f["pr_auc"] for f in folds_metrics])),
        "pr_auc_std": float(np.std([f["pr_auc"] for f in folds_metrics])),
        "f1_mean": float(np.mean([f["f1"] for f in folds_metrics])),
        "f1_std": float(np.std([f["f1"] for f in folds_metrics])),
        "acc_mean": float(np.mean([f["acc"] for f in folds_metrics])),
        "acc_std": float(np.std([f["acc"] for f in folds_metrics])),
        "thr_mean": float(np.mean([f["thr"] for f in folds_metrics])),
    }

    metrics = {"folds": folds_metrics, "aggregate": agg}
    # Save OOF curves
    save_curves(y, oof_prob, outdir, "oof", "OOF")
    return metrics, oof_prob, fold_of_row, thr_of_row


# -------------------- Main --------------------

def main():
    ap = argparse.ArgumentParser(description="AF2 pair classifier with SHAP, predictions bar graph, and (optional) early stopping.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--train_csv", type=str, help="Merged training CSV with Label.")
    g.add_argument("--prs_csv", type=str, help="PRS CSV with Label=1")
    ap.add_argument("--rrs_csv", type=str, help="RRS CSV with Label=0 (required if --prs_csv used)")
    ap.add_argument("--pred_csv", type=str, required=True, help="Unlabeled prediction set CSV")
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--feature_mode", type=str, default="intersection", choices=["intersection", "union"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cv_splits", type=int, default=5)
    ap.add_argument("--threshold_strategy", type=str, default="youden",
                    help="youden (default; balanced TPR-FPR), f1, or fixed:<value>")

    # Practical defaults (overridable)
    ap.add_argument("--n_estimators", type=int, default=800)
    ap.add_argument("--learning_rate", type=float, default=0.05)
    ap.add_argument("--max_depth", type=int, default=4)
    ap.add_argument("--subsample", type=float, default=0.9)
    ap.add_argument("--colsample_bytree", type=float, default=0.9)

    # Flags
    ap.add_argument("--shap", action="store_true", help="Compute SHAP attributions for the final model")
    ap.add_argument("--early_stopping", action="store_true", help="Use early stopping for the final (uncalibrated) model")
    ap.add_argument("--early_stopping_rounds", type=int, default=30, help="Rounds for early stopping (final model only)")

    args = ap.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    invoked_cmd = "python " + " ".join(sys.argv)

    # Load data and stabilize row order → add RowID columns
    train_df, prs_df, rrs_df = read_training(args.prs_csv, args.rrs_csv, args.train_csv)
    train_df = train_df.copy().reset_index(drop=True)
    train_df["RowID_train"] = np.arange(len(train_df)) + 1

    pred_df = pd.read_csv(args.pred_csv).copy().reset_index(drop=True)
    pred_df["RowID_pred"] = np.arange(len(pred_df)) + 1

    if "Label" not in train_df.columns:
        raise ValueError("Training data must include 'Label'.")

    y = train_df["Label"].astype(int).values
    feature_cols = compute_feature_cols(train_df, prs_df, rrs_df, args.feature_mode, label_col="Label")
    if not feature_cols:
        raise ValueError("No numeric feature columns found after feature_mode selection.")

    # Ensure features exist and are numeric
    train_df = coerce_numeric(train_df, feature_cols)
    pred_df = coerce_numeric(pred_df, feature_cols)

    X = train_df[feature_cols].copy()

    # Cross-validated evaluation with per-row assignments (calibrated; no early stopping here)
    metrics_oof, oof_prob, fold_of_row, thr_of_row = cv_evaluate_with_assignments(
        X=X, y=y, numeric_cols=feature_cols,
        n_splits=args.cv_splits, seed=args.seed,
        threshold_strategy=args.threshold_strategy, outdir=outdir,
        n_estimators=args.n_estimators, learning_rate=args.learning_rate, max_depth=args.max_depth,
        subsample=args.subsample, colsample_bytree=args.colsample_bytree
    )

    # Save OOF metrics JSON
    with open(outdir / "metrics_oof.json", "w") as f:
        json.dump({**metrics_oof, "n_rows": len(y)}, f, indent=2)

    # Build a traceable cv_predictions.csv
    cols_to_copy = ["RowID_train", "Label"]
    for opt in ["Interaction", "Category"]:
        if opt in train_df.columns:
            cols_to_copy.append(opt)
    cv_df = train_df[cols_to_copy].copy()
    cv_df["Fold"] = fold_of_row
    cv_df["OOF_Prob"] = oof_prob
    cv_df["OOF_Threshold"] = thr_of_row
    cv_df["OOF_Label"] = (cv_df["OOF_Prob"] >= cv_df["OOF_Threshold"]).astype(int)
    assert len(cv_df) == len(train_df), "cv_predictions length mismatch with training rows."
    cv_df.to_csv(outdir / "cv_predictions.csv", index=False)

    # --- Train final model on ALL training rows ---
    if args.early_stopping:
        # Use uncalibrated pipeline so we can pass eval_set to XGB
        pipe_full = build_pipeline_uncalibrated(
            feature_cols, args.seed,
            args.n_estimators, args.learning_rate, args.max_depth,
            args.subsample, args.colsample_bytree
        )
        # Hold out a small validation split from the training data for early stopping
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.15, random_state=args.seed, stratify=y
        )
        pipe_full.fit(
            X_tr, y_tr,
            xgb__eval_set=[(X_val, y_val)],
            xgb__early_stopping_rounds=args.early_stopping_rounds,
            xgb__verbose=False,
        )
        # Get probabilities on full training for optimistic metrics
        prob_train = pipe_full.predict_proba(X)[:, 1]
    else:
        # Calibrated final model (no early stopping)
        pipe_full = build_pipeline_calibrated(
            feature_cols, args.seed,
            args.n_estimators, args.learning_rate, args.max_depth,
            args.subsample, args.colsample_bytree
        )
        pipe_full.fit(X, y)
        prob_train = pipe_full.predict_proba(X)[:, 1]

    # Optimistic metrics/curves on training
    thr = float(metrics_oof["aggregate"]["thr_mean"])  # Keep F1-optimal CV threshold
    mtrain = metrics_at_threshold(y, prob_train, thr)
    metrics_train = {
        "n_rows": int(len(y)),
        "roc_auc_train": float(roc_auc_score(y, prob_train)),
        "pr_auc_train": float(average_precision_score(y, prob_train)),
        "f1_at_cv_thr": mtrain["f1"],
        "acc_at_cv_thr": mtrain["acc"],
        "cv_threshold_mean": thr,
        "final_model_calibrated": (not args.early_stopping),
        "used_early_stopping": bool(args.early_stopping),
        "early_stopping_rounds": int(args.early_stopping_rounds) if args.early_stopping else None,
    }
    with open(outdir / "metrics_train.json", "w") as f:
        json.dump(metrics_train, f, indent=2)
    save_curves(y, prob_train, outdir, "train", "Train/Optimistic")

    # Permutation importance on full training set
    permutation_importance_df(pipe_full, X, y, feature_cols, outdir / "feature_importance_perm.csv")

    # Predict on the prediction set — hard length alignment + RowID_pred preserved
    X_pred = pred_df[feature_cols].copy()
    pred_prob = pipe_full.predict_proba(X_pred)[:, 1]
    assert len(pred_prob) == len(pred_df), "Prediction vector length does not match prediction dataframe."
    pred_label = (pred_prob >= thr).astype(int)

    pred_out = pred_df.copy()
    pred_out["Pred_Prob"] = pred_prob
    pred_out["Pred_Label"] = pred_label
    pred_out["Decision_Threshold"] = thr
    assert len(pred_out) == len(pred_df), "predictions.csv row count mismatch."
    pred_out.to_csv(outdir / "predictions.csv", index=False)

    # Generate predictions bar graph
    save_predictions_bar_graph(pred_out, thr, outdir)

    # Persist model
    joblib.dump({
        "pipeline": pipe_full,
        "feature_cols": feature_cols,
        "threshold": thr,
        "args": vars(args)
    }, outdir / "model.joblib")

    # --- Optional SHAP on final model ---
    if args.shap:
        try:
            import shap
            if args.early_stopping:
                # Uncalibrated: pull xgb directly
                pre = pipe_full.named_steps["pre"]
                xgb = pipe_full.named_steps["xgb"]
            else:
                # Calibrated: pull estimator from first calibrated submodel
                pre = pipe_full.named_steps["pre"]
                cal = pipe_full.named_steps["clf"]
                # In sklearn 1.0.2, it's 'base_estimator'
                xgb = cal.calibrated_classifiers_[0].base_estimator

            X_mat = pre.transform(X)
            # Always use the original feature column names
            feature_names = feature_cols

            explainer = shap.TreeExplainer(xgb)
            shap_values = explainer(X_mat)

            # Beeswarm
            import matplotlib.pyplot as plt
            try:
                # Create a new SHAP Explanation object with proper feature names
                if hasattr(shap_values, 'values'):
                    # For newer SHAP versions
                    shap_values.feature_names = feature_names
                    shap.plots.beeswarm(shap_values, show=False, max_display=20)
                else:
                    # For older SHAP versions or different output format
                    shap.summary_plot(shap_values, X_mat, feature_names=feature_names, 
                                      show=False, max_display=20, plot_type="dot")
                plt.tight_layout()
                plt.savefig(outdir / "shap_beeswarm.png", dpi=200, bbox_inches="tight")
                plt.close()
            except Exception as e:
                # Log the error for debugging
                with open(outdir / "shap_plot_error.txt", "w") as f:
                    f.write(f"Beeswarm plot error: {str(e)}\n")
                    import traceback
                    f.write(traceback.format_exc())

            # Mean |SHAP|
            try:
                vals = np.abs(shap_values.values) if hasattr(shap_values, "values") else np.abs(shap_values)
                mean_abs = vals.mean(axis=0)
                pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs}) \
                    .sort_values("mean_abs_shap", ascending=False) \
                    .to_csv(outdir / "shap_mean_abs.csv", index=False)
            except Exception:
                pass
        except Exception as e:
            with open(outdir / "shap_error.txt", "w") as f:
                f.write(str(e))

    # Build summary.md (+ glossary)
    n_pos = int((train_df["Label"] == 1).sum())
    n_neg = int((train_df["Label"] == 0).sum())
    files = [
        "metrics_oof.json", "metrics_train.json", "cv_predictions.csv",
        "roc_oof.png", "pr_oof.png", "roc_train.png", "pr_train.png",
        "feature_importance_perm.csv", "feature_importance_perm.png",
        "predictions.csv", "predictions_bar_graph.png", "model.joblib", "summary.md",
    ] + (["shap_beeswarm.png", "shap_mean_abs.csv"] if args.shap else [])

    lines = []
    lines += ["# AF2 Pair Classifier — Summary\n", "## Command\n", f"```\n{invoked_cmd}\n```\n"]
    lines += ["## Training set\n",
              f"- Positives (PRS): **{n_pos}**\n- Negatives (RRS): **{n_neg}**\n",
              f"- Feature mode: **{args.feature_mode}**\n- #Features used: **{len(feature_cols)}**\n"]
    lines += ["## Model params\n",
              f"- n_estimators: **{args.n_estimators}**\n- learning_rate: **{args.learning_rate}**\n",
              f"- max_depth: **{args.max_depth}**\n- subsample: **{args.subsample}**\n- colsample_bytree: **{args.colsample_bytree}**\n",
              f"- early_stopping: **{args.early_stopping}** (rounds={args.early_stopping_rounds if args.early_stopping else 'NA'})\n",
              f"- calibrated_final_model: **{not args.early_stopping}**\n"]
    lines += ["## Threshold\n", f"- Mean CV threshold (F1-opt): **{thr:.4f}**\n"]
    lines += ["## Metrics — Cross-Validated (OOF)\n", "```json\n",
              json.dumps({**metrics_oof["aggregate"], "n_rows": len(y)}, indent=2), "\n```\n"]
    lines += ["## Metrics — Train/Optimistic\n", "```json\n", json.dumps(metrics_train, indent=2), "\n```\n"]
    lines += ["## Files written\n"] + [f"- `{f}`\n" for f in files]

    glossary = """
## Glossary of Terms
- **PRS**: Positive Reference Set (true interactions, Label=1)
- **RRS**: Random Reference Set (negatives, Label=0)
- **Fold**: One split in cross-validation (train on K−1 folds, validate on the remaining 1)
- **OOF**: Out-of-Fold predictions (each row predicted when held out)
- **ROC curve**: TPR vs FPR across thresholds
- **ROC-AUC**: Area under ROC (0.5=random, 1.0=perfect)
- **PR curve**: Precision vs Recall across thresholds
- **PR-AUC**: Area under PR (better for imbalanced data)
- **Precision**: TP / (TP + FP)
- **Recall (TPR)**: TP / (TP + FN)
- **FPR**: FP / (FP + TN)
- **F1-score**: Harmonic mean of Precision & Recall
- **Accuracy**: (TP + TN) / all
- **Threshold**: Probability cutoff for classifying positives
- **Permutation importance**: Drop in performance when a feature is shuffled
- **Optimistic (Train)**: Evaluation on same data as training (overestimates)

## Outputs — One-Liners
- metrics_oof.json: Cross-validation metrics and n_rows
- metrics_train.json: Train/optimistic metrics (AUCs, F1/Acc at CV threshold)
- cv_predictions.csv: RowID_train, Label, (Interaction, Category), Fold, OOF_Prob, OOF_Threshold, OOF_Label
- roc_oof.png / pr_oof.png: CV ROC/PR curves
- roc_train.png / pr_train.png: Train ROC/PR curves
- feature_importance_perm.csv/.png: Permutation-based feature importance
- shap_beeswarm.png / shap_mean_abs.csv: (If --shap) Global SHAP attributions
- predictions.csv: Original prediction rows + RowID_pred, Pred_Prob, Pred_Label, Decision_Threshold
- predictions_bar_graph.png: Bar graph of predictions sorted by probability with threshold line (single continuous plot)
- model.joblib: Serialized pipeline + threshold + args
- summary.md: This summary + glossary
"""
    lines.append(glossary)
    (outdir / "summary.md").write_text("".join(lines))

    # Terminal summary
    print(f"=== Cross-Validation ({args.cv_splits}-fold) ===")
    print(json.dumps(metrics_oof["aggregate"], indent=2))
    print("\n=== Train/Optimistic ===")
    print(json.dumps(metrics_train, indent=2))
    print(f"\nSaved outputs to: {outdir.resolve()}")
    print("Files: " + ", ".join(files))


if __name__ == "__main__":
    main()