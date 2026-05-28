# Quantum Tunneling Feature Extraction and Analysis Pipeline

## Overview

This pipeline extracts quantum tunneling features from AlphaFold3 (AF3) protein-protein interaction structures. It analyzes atomic-level contacts at protein interfaces and computes quantum mechanical properties relevant to proton transfer and electron tunneling. Once the operation is completed, the output can be used in XGBoost analysis.

---

## 1. Interface Extractor: `extract_af_multimer_atomic_info.py`

### Purpose
Extracts atomic coordinates and cross-chain interface contacts from AF3 multimer CIF files.

### What it does
1. Parses mmCIF structure files (supports both gemmi and Biopython)
2. Extracts all atom positions with B-factors and occupancy
3. Computes residue center-of-mass coordinates
4. Identifies cross-chain heavy-atom contacts within a distance cutoff
5. Exports interface contact pairs with precise distances

### Output Files
- **`atoms.csv`**: All atoms with coordinates, B-factors, occupancy
  - Columns: `model_id`, `chain_id`, `resseq`, `icode`, `resname`, `atom_name`, `x`, `y`, `z`, `bfactor`, `occupancy`, `altloc`

- **`residues.csv`**: Residue-level summary with geometric centers
  - Columns: `model_id`, `chain_id`, `resseq`, `icode`, `resname`, `center_x`, `center_y`, `center_z`, `mean_bfactor`, `atom_count`

- **`interface_contacts.csv`**: Cross-chain atomic contacts (the key input for quantum simulations)
  - Columns: `chainA`, `resseqA`, `resnameA`, `atomA`, `chainB`, `resseqB`, `resnameB`, `atomB`, `distance`
  - Only includes heavy atoms (non-hydrogen)
  - Sorted by distance (closest contacts first)

### Parameters
- `--cif`: Path to mmCIF file
- `--outdir`: Output directory
- `--contact-cutoff`: Distance cutoff in Ångströms (default: 5.0 Å)

---

## 2. Quantum Simulator: `compute_qtunneling_qutip_simulation_v4.py`

### Purpose
Simulates quantum mechanical proton/electron tunneling at protein interfaces using donor-acceptor (D-A) pair dynamics with charge-aware electrostatic interactions.

### Key Features

#### Charge-Aware Physics (New in v4)
- **pH-dependent charge estimation**: Automatically computes residue charges based on pKa values and pH
  - Acidic residues (ASP, GLU): Negative at physiological pH
  - Basic residues (LYS, ARG, HIS): Positive at physiological pH

- **Electrostatic interactions**: Computes Coulomb energy with:
  - Debye-Hückel screening for salt effects
  - Distance-dependent coupling modulation
  - On-site energy shifts from local electric fields

- **Coupling modulation**: `J_eff = J_base × (1 + γ × tanh(β × U_coulomb))`
  - Attractive charges (opposite signs) → enhanced coupling
  - Repulsive charges (same signs) → reduced coupling

#### Quantum Model
- **Hamiltonian**: XXZ spin model for qubit dynamics
  - 1D/2D: Isotropic XX coupling (Heisenberg exchange)
  - 3D: Anisotropic XXZ with tunable Δ parameter

- **Sliding window approach**: Constructs local qubit systems
  - Primary D-A pair as qubits 0 and 1
  - Additional neighboring atoms as environmental qubits (up to window size)
  - Distance-weighted coupling: `J(d) = J₀ × exp(-α(d - d₀))`

- **Time evolution**: Unitary dynamics via exact diagonalization
  - Computes full eigenspectrum
  - Tracks quantum state evolution over picosecond timescales

### Output Features (35 columns)

#### Structural Features
- **`QT_PT_pairs`**: Number of donor-acceptor pairs analyzed
- **`QT_PT_min_DA`**: Minimum donor-acceptor distance (Å)

#### Energy Splitting
- **`QT_PT_split_min_meV`**: Minimum energy gap (meV) - closest to ground state
- **`QT_PT_split_mean_meV`**: Mean energy gap across all pairs
- **`QT_PT_split_01_meV`**: Ground to first excited state splitting
- **`QT_bandwidth_meV`**: Total spectral width (max - min eigenvalue)
- **`QT_mean_spacing_meV`**: Average spacing between adjacent energy levels

#### Quantum Coherence
- **`QT_mean_purity`**: Average purity Tr(ρ²) of D-A reduced density matrix (0-1)
- **`QT_min_purity`**: Minimum purity observed during evolution
- **`QT_mean_entropy`**: Average von Neumann entropy S(ρ) in bits
- **`QT_max_entropy`**: Maximum entropy (higher = more decoherence)
- **`QT_std_entropy`**: Standard deviation of entropy over time

#### Quantum Entanglement
- **`QT_max_concurrence`**: Maximum entanglement between D-A pair (0-1)
- **`QT_mean_concurrence`**: Time-averaged concurrence

#### Transfer Dynamics
- **`QT_max_transfer_prob`**: Maximum probability of proton on acceptor site
- **`QT_mean_transfer_prob`**: Time-averaged transfer probability
- **`QT_std_transfer_prob`**: Standard deviation of transfer probability
- **`QT_auc_transfer_prob_s`**: Area under transfer curve (seconds) - total transfer activity
- **`QT_t_of_max_transfer_ps`**: Time of maximum transfer (picoseconds)

#### Coupling Network
- **`QT_J_mean`**: Average coupling strength J between connected sites (eV)
- **`QT_J_max`**: Maximum coupling strength
- **`QT_deg_mean`**: Average connectivity (neighbors per site)
- **`QT_deg_max`**: Maximum connectivity

#### Simulation Metadata
- **`QT_2D_used`**: Boolean - 2D simulation used
- **`QT_3D_used`**: Boolean - 3D simulation used
- **`QT_GPU_used`**: Boolean - GPU (CuPy) backend used
- **`QT_QuTiP_available`**: Boolean - QuTiP library available
- **`QT_simulation_dimension`**: Dimension string (1D/2D/3D)
- **`QT_grid_size`**: Grid size parameter
- **`QT_n_states`**: Number of quantum states
- **`QT_distance_bias`**: Distance bias applied (Å)

### Parameters

#### Physics Parameters
- `--J0`: Base coupling strength (default: 0.05 eV)
- `--alpha`: Exponential decay rate (default: 1.5 Å⁻¹)
- `--d0`: Reference distance (default: 2.8 Å)
- `--Jmax`: Maximum allowed coupling (default: 0.15 eV)
- `--delta-zz`: 3D anisotropy parameter (default: 0.5)

#### Charge Parameters (v4)
- `--use-charges`: Enable charge-aware interactions
- `--charges-csv`: Optional CSV with explicit atom charges
- `--epsilon-r`: Relative permittivity (default: 20.0 for protein interior)
- `--salt-mM`: Salt concentration in mM (default: 150 mM physiological)
- `--gamma-charge`: Coupling modulation strength (default: 1.0)
- `--beta-charge`: Coupling modulation exponent (default: 0.0)
- `--charge-cutoff`: Distance cutoff for charge interactions (default: 8.0 Å)
- `--pH`: pH for residue charge estimation (default: 7.4)

#### Simulation Parameters
- `--window-size`: Number of qubits in sliding window (default: 4)
- `--neighbor-cutoff`: Distance to include neighbors (default: 4.0 Å)
- `--max-pairs`: Maximum D-A pairs to analyze (default: 3)
- `--tmax-ps`: Simulation time in picoseconds (default: 5.0 ps)
- `--nt`: Number of time steps (default: grid_size)
- `--backend`: Computation backend (numpy/cupy/qutip)
- `--dimension`: Spatial dimension (1D/2D/3D)

---

## 3. Wrapper: `add_quantum_features_to_af3_qutipwindow.py`

### Purpose
Orchestrates the full pipeline: extracts interfaces from AF3 structures, runs quantum simulations, and merges results with AF3 summary data.

### Workflow
1. Reads AF3 interaction summary CSV
2. For each interaction:
   - Locates CIF file in folder structure
   - Extracts interface contacts (calls `extract_af_multimer_atomic_info.py`)
   - Runs quantum simulation (calls `compute_qtunneling_qutip_simulation_v4.py`)
   - Collects quantum features
3. Merges quantum features with AF3 summary
4. Outputs two files:
   - **`[output]_QT_only.csv`**: Only quantum features
   - **`[output].csv`**: Merged AF3 + quantum features

### Parameters
All parameters from both extractor and simulator, plus:
- `--input-folder`: Directory with AF3 interaction subfolders
- `--af3-csv`: AF3 summary CSV with `Interaction` column
- `--output-csv`: Output path for merged results
- `--scripts-dir`: Directory containing helper scripts (default: script location)
- `--simulator`: Override simulator version (default: auto-select v4)
- `--verbose`: Print progress messages

### Example Usage
```bash
python add_quantum_features_to_af3_qutipwindow.py \
  --scripts-dir /path/to/scripts \
  --input-folder AF3_MED4_RRS \
  --af3-csv AF3_interaction_summary.csv \
  --output-csv AF3_MED4_RRS_quantum.csv \
  --qutip-dimension 3D --delta-zz 0.8 \
  --window-size 10 --max-pairs 10 --neighbor-cutoff 4.5 \
  --J0 0.05 --alpha 1.3 --d0 2.8 --Jmax 0.15 \
  --tmax-ps 8.0 --nt 600 \
  --backend cupy \
  --use-charges --epsilon-r 20.0 --salt-mM 150.0 \
  --gamma-charge 1.0 --beta-charge 0.2 --charge-cutoff 10.0 \
  --verbose
```

---

## Glossary of Terms

### Quantum Mechanics
- **Qubit**: Two-level quantum system representing donor or acceptor site
- **Hamiltonian**: Energy operator describing the quantum system
- **Eigenvalue**: Energy level of the system
- **Eigenvector**: Quantum state with definite energy
- **Density matrix (ρ)**: Statistical description of quantum state
- **Reduced density matrix**: Quantum state of subsystem after tracing out environment
- **Unitary evolution**: Time evolution preserving quantum probability

### Quantum Properties
- **Purity**: Tr(ρ²), measures "quantumness" (1 = pure state, <1 = mixed/decohered)
- **von Neumann Entropy**: S(ρ) = -Tr(ρ log₂ ρ), quantifies quantum uncertainty
- **Concurrence**: Measure of two-qubit entanglement (0 = separable, 1 = maximally entangled)
- **Coherence**: Ability to maintain quantum superposition
- **Decoherence**: Loss of quantum properties due to environment

### Transfer & Tunneling
- **Donor-Acceptor (D-A) pair**: Source and target sites for proton/electron transfer
- **Transfer probability**: Probability of finding particle on acceptor site
- **Quantum tunneling**: Particle passing through energy barrier via quantum effects
- **Coupling (J)**: Strength of quantum interaction between sites

### Structural
- **Interface contacts**: Atomic pairs from different chains within cutoff distance
- **Sliding window**: Local region including D-A pair and neighboring atoms
- **Heavy atoms**: Non-hydrogen atoms (C, N, O, S, etc.)

### Electrostatics
- **Coulomb energy**: Electrostatic interaction energy between charged particles
- **Debye screening**: Exponential decay of electrostatic interactions in salt solution
- **Debye length (λ_D)**: Characteristic screening distance (~8 Å at 150 mM salt)
- **Relative permittivity (ε_r)**: Dielectric constant (water ≈ 78, protein interior ≈ 20)

---

## Simple Interpretation Guide

### "What do these numbers mean?"

#### 🔴 **Higher = Stronger Quantum Effects**
- **`QT_PT_pairs`**: More donor-acceptor pairs = more potential tunneling pathways
- **`QT_max_transfer_prob`**: Higher values (>0.3) = significant proton/electron transfer
- **`QT_max_concurrence`**: Higher values (>0.5) = strong quantum entanglement
- **`QT_bandwidth_meV`**: Larger spread = more complex quantum dynamics
- **`QT_J_max`**: Stronger coupling = faster quantum communication between sites
- **`QT_deg_max`**: Higher connectivity = more quantum pathways

#### 🔵 **Lower = Stronger Quantum Effects**
- **`QT_PT_min_DA`**: Shorter distance (<2.5 Å) = stronger tunneling (exponential dependence!)
- **`QT_PT_split_min_meV`**: Smaller gap = easier quantum transitions
- **`QT_mean_purity`**: Lower purity (<0.8) = more quantum mixing with environment
- **`QT_mean_entropy`**: Higher entropy = more quantum delocalization/uncertainty

#### ⚖️ **Context-Dependent**
- **`QT_mean_transfer_prob`**:
  - Very low (<0.05): Stable localization, no transfer
  - Moderate (0.05-0.2): Active tunneling/oscillation
  - High (>0.3): Strong transfer, could indicate instability

- **`QT_t_of_max_transfer_ps`**:
  - Early times (<2 ps): Fast quantum dynamics
  - Late times (>5 ps): Slower, more stable transfer

### Physical Intuition

#### Distance Effects
- **<2 Å**: Very strong coupling, rapid tunneling (sub-picosecond)
- **2-3 Å**: Moderate coupling, typical for proton transfer
- **3-5 Å**: Weak coupling, electron tunneling regime
- **>5 Å**: Very weak coupling, negligible quantum effects

#### Energy Scales
- **< 1 meV**: Thermal energy at room temp (~26 meV), very weak splitting
- **1-10 meV**: Typical for weak hydrogen bonds
- **10-100 meV**: Strong interactions, significant quantum character
- **> 100 meV**: Very strong coupling, approaching covalent bond strengths

#### Transfer Timescales
- **< 1 ps**: Ultrafast dynamics, coherent tunneling
- **1-10 ps**: Typical for proton transfer in enzymes
- **10-100 ps**: Slower dynamics, possibly gated by protein motion
- **> 100 ps**: Very slow, likely requires conformational changes

### Biological Relevance

**High quantum tunneling features suggest:**
- Active enzyme catalytic sites
- Proton-coupled electron transfer chains
- Allosteric communication pathways
- Functional protein-protein interactions
- Potential druggable interfaces

**Low quantum tunneling features suggest:**
- Weak or non-functional interactions
- Structural interfaces (not catalytic)
- Long-range electrostatic interactions only
- Targets for disruption rather than enhancement

---

## Quick Reference: Feature Ranges

| Feature | Weak | Moderate | Strong |
|---------|------|----------|--------|
| `QT_PT_min_DA` (Å) | >4.0 | 2.5-4.0 | <2.5 |
| `QT_PT_split_min_meV` | <1 | 1-10 | >10 |
| `QT_max_transfer_prob` | <0.05 | 0.05-0.3 | >0.3 |
| `QT_max_concurrence` | <0.2 | 0.2-0.5 | >0.5 |
| `QT_J_max` (eV) | <0.01 | 0.01-0.05 | >0.05 |
| `QT_mean_purity` | <0.7 | 0.7-0.9 | >0.9 |

---

## Notes on Charge-Aware Simulations (v4)

When `--use-charges` is enabled:
1. Charges are estimated from residue type and pH (or loaded from CSV)
2. Coulomb interactions modify both:
   - **Coupling strengths (J)**: Opposite charges → enhanced, same charges → reduced
   - **On-site energies (ε)**: Local electrostatic field shifts
3. Debye screening accounts for salt (λ_D ≈ 8 Å at 150 mM)
4. Effects are significant within ~10 Å, negligible beyond

**Physical interpretation:**
- Charged interfaces show stronger quantum effects when charges are complementary
- Salt concentration affects range but not close-range interactions (<3 Å)
- pH can dramatically alter quantum properties by changing protonation states

---

## Troubleshooting

**No quantum features generated:**
- Check that CIF files exist in AF3 folder structure
- Verify interface contacts are within cutoff distance
- Ensure donor-acceptor pairs are identified (N/O atoms close to O/N/S atoms)

**All features are NaN:**
- Likely no valid donor-acceptor pairs found
- Try increasing `--contact-cutoff` or `--neighbor-cutoff`
- Check if CIF file contains multiple chains

**Simulation very slow:**
- Reduce `--window-size` (each qubit doubles Hilbert space!)
- Use `--backend cupy` for GPU acceleration
- Decrease `--nt` (number of time steps)

**Charge effects seem wrong:**
- Verify `--pH` is appropriate for your system
- Check `--epsilon-r` (lower in hydrophobic cores, ~4-10)
- Adjust `--salt-mM` for your buffer conditions

---

## Citation & Credits

These scripts implement quantum mechanical models for protein interface dynamics. If you use this pipeline, consider citing relevant literature on:
- Proton-coupled electron transfer in proteins
- Quantum coherence in biological systems
- AlphaFold3 for structure prediction

**Author**: This summery was generated with Claude (Anthropic)
**Version**: v4 with charge-aware interactions was developed by K. Salehi-Ashtiani using ChatGPT 5 [auto mode, pro-subscription]) and Claude code
**Date**: October 2025
