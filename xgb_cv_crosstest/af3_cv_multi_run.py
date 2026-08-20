#!/usr/bin/env python3
"""
af3_cv_multi_run.py
-------------------
Wrapper script that runs af3_cross_validation_v3c.py multiple times with different
seeds and generates aggregate summaries.

Each run uses a different seed (seed, seed+1, seed+2, ...) and outputs to a
separate subdirectory. After all runs complete, a summary folder is created
with aggregate statistics and visualizations.

Usage:
  python af3_cv_multi_run.py \
    --prs_csv PRS_data.csv \
    --rrs_csv RRS_data.csv \
    --output_dir ./multi_run_results \
    --n_runs 5 \
    --seed 42 \
    --threshold_strategy fpr \
    --target_fpr 0.05
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def parse_args():
    """Parse command line arguments."""
    ap = argparse.ArgumentParser(
        description="Run af3_cross_validation_v3c.py multiple times with different seeds.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run 5 times with seeds 42-46
  python af3_cv_multi_run.py \\
    --prs_csv PRS_data.csv --rrs_csv RRS_data.csv \\
    --output_dir ./multi_run_results --n_runs 5 --seed 42

  # Run 10 times with FPR threshold
  python af3_cv_multi_run.py \\
    --prs_csv PRS_data.csv --rrs_csv RRS_data.csv \\
    --output_dir ./multi_run_results --n_runs 10 \\
    --threshold_strategy fpr --target_fpr 0.05
"""
    )

    # Wrapper-specific arguments
    ap.add_argument("--n_runs", type=int, default=100,
                    help="Number of times to run cross-validation (default: 5)")

    # Input options (passed to v3c)
    input_group = ap.add_mutually_exclusive_group(required=False)
    input_group.add_argument("--input_csv", type=str,
                             help="Single CSV with Label column (0=negative, 1=positive)")
    ap.add_argument("--prs_csv", type=str,
                    help="PRS CSV with Label=1 (positives)")
    ap.add_argument("--rrs_csv", type=str,
                    help="RRS CSV with Label=0 (negatives)")

    ap.add_argument("--output_dir", type=str, required=True,
                    help="Parent output directory for all runs")
    ap.add_argument("--n_folds", type=int, default=5,
                    help="Number of folds (default: 5)")
    ap.add_argument("--seed", type=int, default=42,
                    help="Starting random seed (default: 42)")

    # Model hyperparameters
    ap.add_argument("--n_estimators", type=int, default=800)
    ap.add_argument("--learning_rate", type=float, default=0.05)
    ap.add_argument("--max_depth", type=int, default=4)
    ap.add_argument("--subsample", type=float, default=0.9)
    ap.add_argument("--colsample_bytree", type=float, default=0.9)

    # Threshold and calibration
    ap.add_argument("--threshold_strategy", type=str, default="f1",
                    choices=["f1", "youden", "fixed", "fpr"])
    ap.add_argument("--fixed_threshold", type=float, default=0.5)
    ap.add_argument("--target_fpr", type=float, default=0.01)
    ap.add_argument("--no_calibration", action="store_true")
    ap.add_argument("--min_calibration_samples", type=int, default=200)

    # OOF output (always enabled for aggregation)
    ap.add_argument("--oof_out", type=str, default="oof_predictions.csv")

    return ap.parse_args()


def build_v3c_command(args, run_seed: int, run_output_dir: str) -> list:
    """Build the command to run af3_cross_validation_v3c.py."""
    # Get the directory where this script is located
    script_dir = Path(__file__).parent
    v3c_script = script_dir / "af3_cross_validation_v3c.py"

    cmd = [sys.executable, str(v3c_script)]

    # Input files
    if args.input_csv:
        cmd.extend(["--input_csv", args.input_csv])
    else:
        if args.prs_csv:
            cmd.extend(["--prs_csv", args.prs_csv])
        if args.rrs_csv:
            cmd.extend(["--rrs_csv", args.rrs_csv])

    # Output and CV settings
    cmd.extend(["--output_dir", run_output_dir])
    cmd.extend(["--n_folds", str(args.n_folds)])
    cmd.extend(["--seed", str(run_seed)])

    # Model hyperparameters
    cmd.extend(["--n_estimators", str(args.n_estimators)])
    cmd.extend(["--learning_rate", str(args.learning_rate)])
    cmd.extend(["--max_depth", str(args.max_depth)])
    cmd.extend(["--subsample", str(args.subsample)])
    cmd.extend(["--colsample_bytree", str(args.colsample_bytree)])

    # Threshold settings
    cmd.extend(["--threshold_strategy", args.threshold_strategy])
    if args.threshold_strategy == "fixed":
        cmd.extend(["--fixed_threshold", str(args.fixed_threshold)])
    if args.threshold_strategy == "fpr":
        cmd.extend(["--target_fpr", str(args.target_fpr)])

    # Calibration
    if args.no_calibration:
        cmd.append("--no_calibration")
    cmd.extend(["--min_calibration_samples", str(args.min_calibration_samples)])

    # Always save OOF for aggregation
    cmd.append("--save_oof")
    cmd.extend(["--oof_out", args.oof_out])

    return cmd


def aggregate_oof_predictions(run_dirs: list, oof_filename: str) -> pd.DataFrame:
    """Aggregate OOF predictions from all runs."""
    all_oof = []

    for run_dir in run_dirs:
        oof_path = Path(run_dir) / oof_filename
        if oof_path.exists():
            df = pd.read_csv(oof_path)
            run_name = Path(run_dir).name
            df["run"] = run_name
            all_oof.append(df)

    if not all_oof:
        raise ValueError("No OOF prediction files found")

    combined = pd.concat(all_oof, ignore_index=True)
    return combined


def compute_aggregate_stats(combined_oof: pd.DataFrame) -> pd.DataFrame:
    """Compute per-sample aggregate statistics across runs."""
    # Group by pair and compute stats
    agg = combined_oof.groupby("pair").agg(
        label=("label", "first"),
        prob_mean=("oof_prob", "mean"),
        prob_std=("oof_prob", "std"),
        prob_min=("oof_prob", "min"),
        prob_max=("oof_prob", "max"),
        n_runs=("oof_prob", "count")
    ).reset_index()

    # Fill NaN std with 0 (for single runs)
    agg["prob_std"] = agg["prob_std"].fillna(0)

    return agg


def aggregate_fold_metrics(run_dirs: list) -> dict:
    """Aggregate fold metrics from all runs."""
    all_metrics = []

    for run_dir in run_dirs:
        metrics_path = Path(run_dir) / "fold_metrics.json"
        if metrics_path.exists():
            with open(metrics_path) as f:
                data = json.load(f)
                agg = data.get("aggregate", {})
                agg["run"] = Path(run_dir).name
                all_metrics.append(agg)

    if not all_metrics:
        return {}

    # Compute mean and std for each metric
    metrics_df = pd.DataFrame(all_metrics)

    summary = {}
    numeric_cols = ["oof_roc_auc", "oof_pr_auc", "oof_f1", "oof_accuracy",
                    "oof_precision", "oof_recall", "oof_mcc", "threshold",
                    "empirical_fpr_rrs", "prs_pass_rate"]

    for col in numeric_cols:
        if col in metrics_df.columns:
            values = metrics_df[col].dropna()
            if len(values) > 0:
                summary[f"{col}_mean"] = float(values.mean())
                summary[f"{col}_std"] = float(values.std())

    # Confusion matrix totals
    for col in ["oof_tp", "oof_fp", "oof_tn", "oof_fn"]:
        if col in metrics_df.columns:
            values = metrics_df[col].dropna()
            if len(values) > 0:
                summary[f"{col}_mean"] = float(values.mean())
                summary[f"{col}_std"] = float(values.std())

    summary["n_runs"] = len(all_metrics)
    summary["runs"] = [m["run"] for m in all_metrics]

    return summary


def save_aggregate_bar_plot(agg_stats: pd.DataFrame, threshold: float,
                            out_path: Path, title: str):
    """Bar plot of aggregate predictions with error bars, separate PRS/RRS panels."""
    # Separate PRS and RRS
    prs = agg_stats[agg_stats["label"] == 1].copy()
    rrs = agg_stats[agg_stats["label"] == 0].copy()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # --- PRS plot ---
    prs_sorted = prs.sort_values("prob_mean", ascending=False)
    prs_pred = (prs_sorted["prob_mean"] >= threshold).astype(int)
    n_tp = int((prs_pred == 1).sum())
    n_fn = int((prs_pred == 0).sum())

    prs_colors = ['#009E73' if p == 1 else '#D55E00' for p in prs_pred]

    x_prs = np.arange(len(prs_sorted))
    axes[0].bar(x_prs, prs_sorted["prob_mean"], yerr=prs_sorted["prob_std"],
                color=prs_colors, width=1.0, edgecolor='none', capsize=0, alpha=0.8)
    axes[0].axhline(y=threshold, color='black', linestyle='--', linewidth=2.0)
    axes[0].set_xlabel("PRS samples (sorted by mean probability)", fontsize=11)
    axes[0].set_ylabel("P(Positive Interaction)", fontsize=11)
    axes[0].set_title(f"PRS (Label=1, n={len(prs)})\nTP={n_tp} ({100*n_tp/len(prs):.1f}%), FN={n_fn} ({100*n_fn/len(prs):.1f}%)", fontsize=12)

    prs_legend = [
        Patch(facecolor='#009E73', label=f'TP: pred=1 (n={n_tp})'),
        Patch(facecolor='#D55E00', label=f'FN: pred=0 (n={n_fn})'),
        plt.Line2D([0], [0], color='black', linestyle='--', linewidth=2, label=f'Threshold = {threshold:.3f}')
    ]
    axes[0].legend(handles=prs_legend, loc='upper right', fontsize=10)

    # --- RRS plot ---
    rrs_sorted = rrs.sort_values("prob_mean", ascending=False)
    rrs_pred = (rrs_sorted["prob_mean"] >= threshold).astype(int)
    n_tn = int((rrs_pred == 0).sum())
    n_fp = int((rrs_pred == 1).sum())

    rrs_colors = ['#E69F00' if p == 1 else '#56B4E9' for p in rrs_pred]

    x_rrs = np.arange(len(rrs_sorted))
    axes[1].bar(x_rrs, rrs_sorted["prob_mean"], yerr=rrs_sorted["prob_std"],
                color=rrs_colors, width=1.0, edgecolor='none', capsize=0, alpha=0.8)
    axes[1].axhline(y=threshold, color='black', linestyle='--', linewidth=2.0)
    axes[1].set_xlabel("RRS samples (sorted by mean probability)", fontsize=11)
    axes[1].set_ylabel("P(Positive Interaction)", fontsize=11)
    axes[1].set_title(f"RRS (Label=0, n={len(rrs)})\nTN={n_tn} ({100*n_tn/len(rrs):.1f}%), FP={n_fp} ({100*n_fp/len(rrs):.1f}%)", fontsize=12)

    rrs_legend = [
        Patch(facecolor='#56B4E9', label=f'TN: pred=0 (n={n_tn})'),
        Patch(facecolor='#E69F00', label=f'FP: pred=1 (n={n_fp})'),
        plt.Line2D([0], [0], color='black', linestyle='--', linewidth=2, label=f'Threshold = {threshold:.3f}')
    ]
    axes[1].legend(handles=rrs_legend, loc='upper right', fontsize=10)

    fig.suptitle(f"{title}\n(bars show mean, error bars show std across runs)", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_aggregate_histogram(agg_stats: pd.DataFrame, threshold: float,
                             out_path: Path, title: str):
    """Histogram of aggregate predictions, separate PRS/RRS panels."""
    prs = agg_stats[agg_stats["label"] == 1]
    rrs = agg_stats[agg_stats["label"] == 0]

    # Predictions based on mean probability
    prs_pred = (prs["prob_mean"] >= threshold).astype(int)
    rrs_pred = (rrs["prob_mean"] >= threshold).astype(int)

    n_tp = int((prs_pred == 1).sum())
    n_fn = int((prs_pred == 0).sum())
    n_tn = int((rrs_pred == 0).sum())
    n_fp = int((rrs_pred == 1).sum())

    # Common bin range
    all_probs = agg_stats["prob_mean"]
    bin_range = (all_probs.min(), all_probs.max())
    bins = 30

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- PRS histogram ---
    tp_probs = prs.loc[prs_pred == 1, "prob_mean"]
    fn_probs = prs.loc[prs_pred == 0, "prob_mean"]

    if len(fn_probs) > 0:
        axes[0].hist(fn_probs, bins=bins, range=bin_range, alpha=0.7, color='#D55E00',
                     label=f'FN: pred=0 (n={n_fn})')
    if len(tp_probs) > 0:
        axes[0].hist(tp_probs, bins=bins, range=bin_range, alpha=0.7, color='#009E73',
                     label=f'TP: pred=1 (n={n_tp})')

    axes[0].axvline(x=threshold, color='black', linestyle='--', linewidth=2.5,
                    label=f'Threshold = {threshold:.3f}')
    axes[0].set_xlabel("Mean Predicted Probability", fontsize=11)
    axes[0].set_ylabel("Count", fontsize=11)
    axes[0].set_title(f"PRS (Label=1, n={len(prs)})\nTP={n_tp} ({100*n_tp/len(prs):.1f}%), FN={n_fn} ({100*n_fn/len(prs):.1f}%)", fontsize=12)
    axes[0].legend(fontsize=10)

    # --- RRS histogram ---
    tn_probs = rrs.loc[rrs_pred == 0, "prob_mean"]
    fp_probs = rrs.loc[rrs_pred == 1, "prob_mean"]

    if len(fp_probs) > 0:
        axes[1].hist(fp_probs, bins=bins, range=bin_range, alpha=0.7, color='#E69F00',
                     label=f'FP: pred=1 (n={n_fp})')
    if len(tn_probs) > 0:
        axes[1].hist(tn_probs, bins=bins, range=bin_range, alpha=0.7, color='#56B4E9',
                     label=f'TN: pred=0 (n={n_tn})')

    axes[1].axvline(x=threshold, color='black', linestyle='--', linewidth=2.5,
                    label=f'Threshold = {threshold:.3f}')
    axes[1].set_xlabel("Mean Predicted Probability", fontsize=11)
    axes[1].set_ylabel("Count", fontsize=11)
    axes[1].set_title(f"RRS (Label=0, n={len(rrs)})\nTN={n_tn} ({100*n_tn/len(rrs):.1f}%), FP={n_fp} ({100*n_fp/len(rrs):.1f}%)", fontsize=12)
    axes[1].legend(fontsize=10)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_aggregate_pie(agg_stats: pd.DataFrame, threshold: float,
                       out_path: Path, title: str):
    """Pie charts showing aggregate TP/FN/FP/TN breakdown."""
    prs = agg_stats[agg_stats["label"] == 1]
    rrs = agg_stats[agg_stats["label"] == 0]

    # Predictions based on mean probability
    prs_pred = (prs["prob_mean"] >= threshold).astype(int)
    rrs_pred = (rrs["prob_mean"] >= threshold).astype(int)

    n_tp = int((prs_pred == 1).sum())
    n_fn = int((prs_pred == 0).sum())
    n_tn = int((rrs_pred == 0).sum())
    n_fp = int((rrs_pred == 1).sum())
    total = len(agg_stats)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    # PRS pie
    prs_sizes = [n_tp, n_fn]
    prs_labels = [f'TP (pred=1)\nn={n_tp}\n({100*n_tp/len(prs):.1f}%)',
                  f'FN (pred=0)\nn={n_fn}\n({100*n_fn/len(prs):.1f}%)']
    prs_colors = ['#009E73', '#D55E00']

    axes[0].pie(prs_sizes, labels=prs_labels, colors=prs_colors,
                autopct='', startangle=90, explode=(0.02, 0.02),
                textprops={'fontsize': 11})
    axes[0].set_title(f'PRS (Label=1, n={len(prs)})\nHow many predicted correctly?', fontsize=13)

    # RRS pie
    rrs_sizes = [n_tn, n_fp]
    rrs_labels = [f'TN (pred=0)\nn={n_tn}\n({100*n_tn/len(rrs):.1f}%)',
                  f'FP (pred=1)\nn={n_fp}\n({100*n_fp/len(rrs):.1f}%)']
    rrs_colors = ['#56B4E9', '#E69F00']

    axes[1].pie(rrs_sizes, labels=rrs_labels, colors=rrs_colors,
                autopct='', startangle=90, explode=(0.02, 0.02),
                textprops={'fontsize': 11})
    axes[1].set_title(f'RRS (Label=0, n={len(rrs)})\nHow many predicted correctly?', fontsize=13)

    fig.suptitle(f"{title}\nTotal: {total} samples | Accuracy: {100*(n_tp+n_tn)/total:.1f}%", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_metrics_comparison_plot(run_dirs: list, out_path: Path):
    """Bar plot comparing metrics across runs."""
    all_metrics = []

    for run_dir in run_dirs:
        metrics_path = Path(run_dir) / "fold_metrics.json"
        if metrics_path.exists():
            with open(metrics_path) as f:
                data = json.load(f)
                agg = data.get("aggregate", {})
                agg["run"] = Path(run_dir).name
                all_metrics.append(agg)

    if not all_metrics:
        return

    metrics_df = pd.DataFrame(all_metrics)
    runs = metrics_df["run"].tolist()

    metrics_to_plot = ["oof_roc_auc", "oof_pr_auc", "oof_f1", "oof_accuracy", "oof_precision", "oof_recall"]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for ax, metric in zip(axes, metrics_to_plot):
        if metric in metrics_df.columns:
            values = metrics_df[metric].values
            x = np.arange(len(runs))
            ax.bar(x, values, color='#0173B2')
            ax.set_xticks(x)
            ax.set_xticklabels([r.replace("run_seed_", "s") for r in runs], rotation=45, ha='right')
            ax.set_ylabel(metric.replace("oof_", "").replace("_", " ").title(), fontsize=10)
            ax.set_title(f"{metric.replace('oof_', '').replace('_', ' ').title()}", fontsize=12)
            ax.set_ylim(0, 1)
            if len(values) > 0:
                ax.axhline(y=np.mean(values), color='#D55E00', linestyle='--',
                           label=f'Mean = {np.mean(values):.3f}')
                ax.legend(fontsize=9)

    plt.suptitle("Metrics Comparison Across Runs", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_wrapper_command_md(args, run_dirs: list, out_path: Path):
    """Save the wrapper command documentation."""
    cmd_parts = ["python af3_cv_multi_run.py"]

    if args.input_csv:
        cmd_parts.append(f"    --input_csv {args.input_csv}")
    else:
        if args.prs_csv:
            cmd_parts.append(f"    --prs_csv {args.prs_csv}")
        if args.rrs_csv:
            cmd_parts.append(f"    --rrs_csv {args.rrs_csv}")

    cmd_parts.append(f"    --output_dir {args.output_dir}")
    cmd_parts.append(f"    --n_runs {args.n_runs}")
    cmd_parts.append(f"    --seed {args.seed}")
    cmd_parts.append(f"    --n_folds {args.n_folds}")
    cmd_parts.append(f"    --threshold_strategy {args.threshold_strategy}")

    if args.threshold_strategy == "fpr":
        cmd_parts.append(f"    --target_fpr {args.target_fpr}")
    if args.threshold_strategy == "fixed":
        cmd_parts.append(f"    --fixed_threshold {args.fixed_threshold}")

    lines = [
        "# Multi-Run Cross-Validation Command",
        "",
        "```bash",
        " \\\n".join(cmd_parts),
        "```",
        "",
        "## Run Details",
        "",
        f"- **Number of runs**: {args.n_runs}",
        f"- **Starting seed**: {args.seed}",
        f"- **Seeds used**: {args.seed} to {args.seed + args.n_runs - 1}",
        "",
        "## Individual Run Directories",
        "",
    ]

    for run_dir in run_dirs:
        lines.append(f"- `{Path(run_dir).name}/`")

    lines.extend([
        "",
        "## Aggregation",
        "",
        "The `summary/` folder contains:",
        "- `aggregate_oof_predictions.csv`: Per-sample mean/std probabilities across runs",
        "- `aggregate_metrics.json`: Mean/std of all metrics across runs",
        "- `aggregate_summary.txt`: Human-readable summary",
        "- Visualization plots showing aggregate results",
    ])

    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def fmt_mean_std(mean_val, std_val):
    """Format mean ± std."""
    if mean_val is None or std_val is None:
        return "NA"
    return f"{mean_val:.4f} ± {std_val:.4f}"


def main():
    args = parse_args()

    # Validate input arguments
    if args.input_csv is None and (args.prs_csv is None or args.rrs_csv is None):
        print("Error: Either --input_csv OR both --prs_csv and --rrs_csv must be provided",
              file=sys.stderr)
        sys.exit(1)

    # Create parent output directory
    parent_dir = Path(args.output_dir)
    parent_dir.mkdir(parents=True, exist_ok=True)

    print(f"=" * 60, file=sys.stderr)
    print(f"AF3 Cross-Validation Multi-Run Wrapper", file=sys.stderr)
    print(f"=" * 60, file=sys.stderr)
    print(f"Number of runs: {args.n_runs}", file=sys.stderr)
    print(f"Starting seed: {args.seed}", file=sys.stderr)
    print(f"Output directory: {parent_dir}", file=sys.stderr)
    print(f"=" * 60, file=sys.stderr)

    run_dirs = []
    successful_runs = 0

    # Execute multiple runs
    for i in range(args.n_runs):
        run_seed = args.seed + i
        run_name = f"run_seed_{run_seed}"
        run_output_dir = str(parent_dir / run_name)
        run_dirs.append(run_output_dir)

        print(f"\n{'='*60}", file=sys.stderr)
        print(f"Run {i+1}/{args.n_runs} (seed={run_seed})", file=sys.stderr)
        print(f"Output: {run_output_dir}", file=sys.stderr)
        print(f"{'='*60}", file=sys.stderr)

        cmd = build_v3c_command(args, run_seed, run_output_dir)

        try:
            result = subprocess.run(cmd, check=True, capture_output=False)
            successful_runs += 1
            print(f"Run {i+1} completed successfully.", file=sys.stderr)
        except subprocess.CalledProcessError as e:
            print(f"Warning: Run {i+1} failed with exit code {e.returncode}", file=sys.stderr)
        except Exception as e:
            print(f"Warning: Run {i+1} failed with error: {e}", file=sys.stderr)

    if successful_runs == 0:
        print("Error: All runs failed. Cannot generate summary.", file=sys.stderr)
        sys.exit(1)

    # Create summary directory
    print(f"\n{'='*60}", file=sys.stderr)
    print(f"Generating aggregate summary...", file=sys.stderr)
    print(f"{'='*60}", file=sys.stderr)

    summary_dir = parent_dir / "summary"
    summary_dir.mkdir(exist_ok=True)

    # Aggregate OOF predictions
    try:
        combined_oof = aggregate_oof_predictions(run_dirs, args.oof_out)
        agg_stats = compute_aggregate_stats(combined_oof)

        # Save aggregate OOF predictions
        agg_stats.to_csv(summary_dir / "aggregate_oof_predictions.csv", index=False)
        print(f"  Saved aggregate OOF predictions", file=sys.stderr)
    except Exception as e:
        print(f"Warning: Could not aggregate OOF predictions: {e}", file=sys.stderr)
        agg_stats = None

    # Aggregate metrics
    agg_metrics = aggregate_fold_metrics(run_dirs)

    # Get threshold for plotting
    threshold = agg_metrics.get("threshold_mean", 0.5)

    # Save aggregate metrics
    with open(summary_dir / "aggregate_metrics.json", "w") as f:
        json.dump(agg_metrics, f, indent=2)
    print(f"  Saved aggregate metrics", file=sys.stderr)

    # Generate aggregate plots
    if agg_stats is not None:
        save_aggregate_bar_plot(agg_stats, threshold, summary_dir / "aggregate_predictions_bar.png",
                                "Aggregate Cross-Validation Predictions")
        save_aggregate_histogram(agg_stats, threshold, summary_dir / "aggregate_predictions_histogram.png",
                                 "Aggregate Probability Distribution")
        save_aggregate_pie(agg_stats, threshold, summary_dir / "aggregate_predictions_pie.png",
                           "Aggregate Prediction Breakdown")
        print(f"  Saved aggregate plots", file=sys.stderr)

    # Metrics comparison across runs
    save_metrics_comparison_plot(run_dirs, summary_dir / "metrics_across_runs.png")
    print(f"  Saved metrics comparison plot", file=sys.stderr)

    # Save command documentation
    save_wrapper_command_md(args, run_dirs, summary_dir / "command.md")

    # Generate summary text
    summary_lines = [
        "=" * 60,
        "MULTI-RUN CROSS-VALIDATION SUMMARY",
        "=" * 60,
        "",
        "Configuration:",
        f"  Number of runs: {args.n_runs}",
        f"  Successful runs: {successful_runs}",
        f"  Seeds: {args.seed} to {args.seed + args.n_runs - 1}",
        f"  Folds per run: {args.n_folds}",
        f"  Threshold strategy: {args.threshold_strategy}",
        "",
        "Aggregate Metrics (mean ± std across runs):",
        f"  ROC-AUC:   {fmt_mean_std(agg_metrics.get('oof_roc_auc_mean'), agg_metrics.get('oof_roc_auc_std'))}",
        f"  PR-AUC:    {fmt_mean_std(agg_metrics.get('oof_pr_auc_mean'), agg_metrics.get('oof_pr_auc_std'))}",
        f"  F1:        {fmt_mean_std(agg_metrics.get('oof_f1_mean'), agg_metrics.get('oof_f1_std'))}",
        f"  Accuracy:  {fmt_mean_std(agg_metrics.get('oof_accuracy_mean'), agg_metrics.get('oof_accuracy_std'))}",
        f"  Precision: {fmt_mean_std(agg_metrics.get('oof_precision_mean'), agg_metrics.get('oof_precision_std'))}",
        f"  Recall:    {fmt_mean_std(agg_metrics.get('oof_recall_mean'), agg_metrics.get('oof_recall_std'))}",
        f"  MCC:       {fmt_mean_std(agg_metrics.get('oof_mcc_mean'), agg_metrics.get('oof_mcc_std'))}",
        "",
        f"  Threshold: {fmt_mean_std(agg_metrics.get('threshold_mean'), agg_metrics.get('threshold_std'))}",
        f"  FPR on RRS: {fmt_mean_std(agg_metrics.get('empirical_fpr_rrs_mean'), agg_metrics.get('empirical_fpr_rrs_std'))}",
        f"  PRS pass rate: {fmt_mean_std(agg_metrics.get('prs_pass_rate_mean'), agg_metrics.get('prs_pass_rate_std'))}",
        "",
        "Confusion Matrix (mean ± std):",
        f"  TP: {fmt_mean_std(agg_metrics.get('oof_tp_mean'), agg_metrics.get('oof_tp_std'))}",
        f"  FP: {fmt_mean_std(agg_metrics.get('oof_fp_mean'), agg_metrics.get('oof_fp_std'))}",
        f"  TN: {fmt_mean_std(agg_metrics.get('oof_tn_mean'), agg_metrics.get('oof_tn_std'))}",
        f"  FN: {fmt_mean_std(agg_metrics.get('oof_fn_mean'), agg_metrics.get('oof_fn_std'))}",
        "",
        "=" * 60,
    ]

    summary_text = "\n".join(summary_lines)
    print("\n" + summary_text, file=sys.stderr)

    with open(summary_dir / "aggregate_summary.txt", "w") as f:
        f.write(summary_text)

    print(f"\nDone. Outputs written to: {parent_dir}", file=sys.stderr)
    print(f"Summary in: {summary_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
