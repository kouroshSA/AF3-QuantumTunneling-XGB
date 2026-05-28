# AF3-QuantumTunneling-XGB

**AlphaFold3 → Quantum Tunneling (sliding-window qubit simulation) → XGBoost PPI classifier**

A three-step pipeline that takes a folder of AlphaFold3 (AF3) multimer
predictions, augments the standard AF3 confidence summary with per-interface
quantum-tunneling features computed from a charge-aware sliding-window qubit
simulation, and finally classifies unknown protein-protein interactions (PPIs)
with an XGBoost model trained on a Positive Reference Set (PRS) and a Random
Reference Set (RRS), including SHAP-based feature attribution.

See [`SUMMARY.md`](SUMMARY.md) for the full description of steps 1 and 2 and
the meaning of every output column, and [`QT_METRICS.md`](QT_METRICS.md) for a
glossary-style reference of the quantum-tunneling metrics.

---

## Pipeline overview

```
            Step 1                    Step 2                       Step 3
   AF3 multimer CIFs    ──►   Sliding-window qubit    ──►   XGBoost classifier
   + AF3 confidences           simulation (QuTiP /              with SHAP
   ───────────────             NumPy / CuPy)                ───────────────
   (AF3_alphafold_           (extract_af_multimer_         (af2-3_pair_
    interaction_              atomic_info.py +              classifier_
    analyzer.py)              compute_qtunneling_           w_shap_c.py)
                              qutip_simulation_v4.py;
                              orchestrated by
                              add_quantum_features_
                              to_af3_qutipwindow.py)
```

---

## Scripts

| Script | Role |
|---|---|
| `AF3_alphafold_interaction_analyzer.py` | Walk an AF3 output folder and emit a per-interaction CSV (`AF3_interaction_summary_*.csv`) with confidence metrics (ipTM, pTM, pLDDT, chain info, etc.). This CSV drives every later step. |
| `extract_af_multimer_atomic_info.py` | Parse one mmCIF file and write `atoms.csv`, `residues.csv`, and `interface_contacts.csv` (cross-chain heavy-atom contacts within `--contact-cutoff`). |
| `compute_qtunneling_qutip_simulation_v4.py` | Sliding-window qubit simulation over the donor-acceptor pairs found at the interface. 1D/2D XX or 3D XXZ Hamiltonian, charge-aware (pH/pKa + Debye-Hückel screened Coulomb), NumPy / CuPy / QuTiP backends. Emits a single-row CSV of QT features per interaction. |
| `add_quantum_features_to_af3_qutipwindow.py` | Wrapper that orchestrates step 2 end-to-end: for each interaction in the AF3 summary CSV, find its CIF, run the extractor, run the simulator, then merge the resulting QT features into a combined CSV (and a `_QT_only.csv` companion). |
| `af2-3_pair_classifier_w_shap_c.py` | Step 3. Cross-validated XGBoost classifier trained on labeled PRS/RRS tables, applied to an unlabeled prediction set. Outputs OOF and train metrics, ROC/PR curves, permutation importance, optional SHAP attributions, a ranked-probability bar graph, the calibrated model (`model.joblib`), and a `summary.md`. |

---

## Requirements

- Python ≥ 3.9
- Core: `numpy`, `pandas`, `scikit-learn`, `xgboost`, `matplotlib`, `joblib`
- Structure parsing: `gemmi` (preferred) or `biopython`
- Quantum simulation (any one suffices):
  - `numpy` (CPU, always works)
  - `cupy` (GPU; tested on an RTX 3090 — recommended for `--window-size ≥ 10`)
  - `qutip` (optional fallback)
- Step 3 attributions: `shap` (only when invoked with `--shap`)

A typical environment:

```bash
pip install numpy pandas scikit-learn xgboost matplotlib joblib gemmi shap
# Optional GPU backend for step 2:
pip install cupy-cuda12x   # match your CUDA version
# Optional QuTiP backend:
pip install qutip
```

---

## Step 1 — Build the AF3 interaction summary

```bash
python AF3_alphafold_interaction_analyzer.py /path/to/af3_output_folder
```

Produces an `AF3_interaction_summary_<folder>.csv` with one row per interaction
and an `Interaction` column that subsequent steps use to locate the matching
CIF subfolder.

---

## Step 2 — Add quantum-tunneling features

Practical settings used for the published Qubit1plus runs (window size 10,
max-pairs 10, 3D XXZ with Δ=0.8, charge-aware physiological conditions, GPU):

```bash
python add_quantum_features_to_af3_qutipwindow.py \
  --scripts-dir /path/to/Qubit1plus_AF3_XGB \
  --input-folder AF3_MED4_PRS \
  --af3-csv     AF3_interaction_summary_MED4_PRS.csv \
  --output-csv  AF3_MED4_PRS_10QT_QT_charged.csv \
  --qutip-dimension 3D --delta-zz 0.8 \
  --window-size 10 --max-pairs 10 --neighbor-cutoff 4.5 \
  --J0 0.05 --alpha 1.3 --d0 2.8 --Jmax 0.15 \
  --tmax-ps 8.0 --nt 600 \
  --backend cupy \
  --use-charges --epsilon-r 20.0 --salt-mM 150.0 \
  --gamma-charge 1.0 --beta-charge 0.2 --charge-cutoff 10.0 \
  --simulator compute_qtunneling_qutip_simulation_v4.py \
  --verbose
```

Two output CSVs are written:
- `<output>.csv` — original AF3 summary columns + ~35 `QT_*` columns
- `<output>_QT_only.csv` — `Interaction` + QT columns only (useful for the
  "QT-only" ablation runs)

To test the sensitivity of the model to small interface-distance shifts, add
e.g. `--distance-bias -0.5` to compress all contact distances by 0.5 Å before
the simulation runs.

The full list of CLI flags (physics, charge, simulation, runtime) is documented
in [`SUMMARY.md`](SUMMARY.md) §2-3.

---

## Step 3 — XGBoost classification + SHAP

Train on labeled PRS (Label=1) and RRS (Label=0) and score an unlabeled
prediction set:

```bash
python af2-3_pair_classifier_w_shap_c.py \
  --prs_csv  AF3_MED4_PRS_10QT_QT_charged.csv \
  --rrs_csv  AF3_MED4_RRS_10QT_QT_charged.csv \
  --pred_csv AF3_interaction_summary_p0.99_3xmodels_not_shared_w_Y2H_10QT_QT_charged.csv \
  --output_dir ./run_p0.99_3xmodels_not_shared_w_Y2H_10QT_QT_charged \
  --feature_mode intersection \
  --shap
```

Defaults: 5-fold stratified CV, calibrated XGBoost (`n_estimators=800`,
`learning_rate=0.05`, `max_depth=4`, `subsample=0.9`, `colsample_bytree=0.9`),
F1-optimal threshold. Add `--early_stopping` to switch the final model to an
early-stopped (uncalibrated) one.

`--feature_mode intersection` uses only numeric columns shared between the
training and prediction tables (recommended); `union` keeps anything numeric
in either side and imputes the rest.

`output_dir` will contain:

```
metrics_oof.json              # CV (out-of-fold) ROC-AUC, PR-AUC, F1, Acc, ...
metrics_train.json            # Train-on-all (optimistic) version of the same
cv_predictions.csv            # Per-row OOF probabilities and labels
roc_oof.png / pr_oof.png      # CV curves
roc_train.png / pr_train.png  # Train curves
feature_importance_perm.csv   # Permutation importance (with .png)
predictions.csv               # Pred_Prob, Pred_Label, Decision_Threshold per row
predictions_bar_graph.png     # Probability-ranked bar chart with threshold line
shap_beeswarm.png             # (if --shap) global SHAP attributions
shap_mean_abs.csv             # (if --shap) mean |SHAP| per feature
model.joblib                  # Pipeline + threshold + invocation args
summary.md                    # Command, sizes, threshold, metrics, glossary
```

---

## Repository layout

```
.
├── AF3_alphafold_interaction_analyzer.py        # Step 1
├── extract_af_multimer_atomic_info.py           # Step 2a (called by wrapper)
├── compute_qtunneling_qutip_simulation_v4.py    # Step 2b (called by wrapper)
├── add_quantum_features_to_af3_qutipwindow.py   # Step 2 wrapper
├── af2-3_pair_classifier_w_shap_c.py            # Step 3
├── SUMMARY.md            # Full pipeline + QT-feature description
├── QT_METRICS.md         # Reference for every QT_* column
├── AF3_and_quantum_feature_summaries.docx
├── LICENSE.md            # MIT
└── README.md
```

The local `git.ignore/` folder (sample inputs/outputs, slides, command history)
is intentionally excluded from the repository via `.gitignore`.

---

## Citation / credits

- v4 of the qubit simulator (charge-aware XXZ, sliding window) was developed by
  K. Salehi-Ashtiani with assistance from ChatGPT 5 and Claude Code.
- If you use this pipeline, please cite relevant literature on proton-coupled
  electron transfer in proteins, quantum coherence in biological systems, and
  AlphaFold3 for structure prediction.

## License

MIT — see [`LICENSE.md`](LICENSE.md).
