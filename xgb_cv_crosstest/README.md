# XGBoost cross-validation & multi-seed cross-dataset tests

- `af3_cross_validation_v3c.py` — one stratified K-fold CV run (OOF metrics, threshold
  strategies: youden [default], f1, fixed, fpr; SHAP/plots).
- `af3_cv_multi_run.py` — wrapper: runs the above over N seeds (`--n_runs`, **default 100**)
  and aggregates mean±std. Use `--threshold_strategy youden`.
- `xgb_cross_multiseed.py` — multi-seed **cross-dataset** test: train on (pos,neg) with N
  seeds (**default 100**), predict a held-out test set each time, report test ROC/PR-AUC
  mean±std across seeds plus the seed-ensemble (mean-probability) AUC.
  Usage: `xgb_cross_multiseed.py <pos> <neg> <test_pos> <test_neg> <label> <outdir> [n_seeds=100] [seed0=42]`
