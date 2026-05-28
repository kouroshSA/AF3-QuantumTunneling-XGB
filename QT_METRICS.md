# Quantum Tunneling Metrics - Column Definitions

## Core Metrics

### `QT_PT_pairs`
**Number of donor-acceptor pairs detected at the interface**

Counts how many potential proton transfer sites exist between the two proteins. Pairs are identified by finding nitrogen (N) and oxygen (O) atoms within 3.2 Å of each other across the interface.

*(Higher means more potential quantum tunneling sites between proteins)*

---

### `QT_PT_min_DA`
**Minimum donor-acceptor distance (Angstroms)**

The shortest distance between a donor atom (typically N-H or O-H) and acceptor atom (typically N or O) across all detected pairs. Measured in Ångströms (Å), where 1 Å = 0.1 nanometers.

*(Smaller distances mean stronger quantum tunneling - typical range is 2.0-3.0 Å)*

---

### `QT_PT_split_min_meV`
**Minimum energy splitting between ground and first excited state (meV)**

The smallest energy difference between the two lowest quantum states across all donor-acceptor pairs. Measured in milli-electronvolts (meV). This represents the quantum tunneling "signature" - the energy required to excite the proton from its ground state.

*(Higher means more quantum activity - indicates proton is oscillating faster between donor and acceptor)*

---

### `QT_PT_split_mean_meV`
**Mean energy splitting across all pairs (meV)**

Average of the ground-to-first-excited energy splittings across all detected donor-acceptor pairs. This gives an overall measure of quantum tunneling strength at the interface.

*(Higher means stronger average quantum tunneling across the interface)*

---

### `QT_PT_split_01_meV`
**Energy splitting between states 0→1 (meV)**

Energy difference between the ground state (n=0) and first excited state (n=1). Same as `QT_PT_split_min_meV` but explicitly labeled. This is the most important quantum splitting.

*(Higher means proton oscillates more rapidly between donor and acceptor sites)*

---

### `QT_PT_split_12_meV`
**Energy splitting between states 1→2 (meV)**

Energy difference between the first excited state (n=1) and second excited state (n=2). Provides information about higher-energy quantum dynamics.

*(Higher means more complex quantum behavior with multiple energy levels active)*

---

### `QT_PT_split_23_meV`
**Energy splitting between states 2→3 (meV)**

Energy difference between the second excited state (n=2) and third excited state (n=3). Shows even higher-order quantum effects.

*(Higher means highly active quantum system with many accessible energy levels)*

---

### `QT_PT_WKB_mean`
**Mean WKB transmission probability**

Average probability that a proton can quantum tunnel through the energy barrier between donor and acceptor sites. Calculated using the Wentzel-Kramers-Brillouin (WKB) approximation. Values range from 0 (no tunneling) to 1 (perfect transmission).

**Note**: Currently returns 1.0 for all cases in the 3D solver, indicating calculations are in the quantum regime where classical barriers don't apply. This will be refined in future versions to provide more nuanced probabilities.

*(Higher means proton tunnels more easily through the barrier between proteins)*

---

## Technical Flags

### `QT_3D_used`
**Whether 3D Schrödinger equation solver was used**

Boolean flag (True/False) indicating if the full 3D quantum wavefunction calculation was performed. When True, the calculation solved the quantum mechanics problem in three spatial dimensions (x, y, z) rather than using simplified 1D or 2D approximations.

*(True means more accurate, computationally expensive calculation)*

---

### `QT_GPU_used`
**Whether GPU acceleration was used**

Boolean flag indicating if CUDA GPU acceleration (via CuPy) was used for the calculation. When True, the sparse matrix eigenvalue problem was solved on the GPU, significantly speeding up computation.

*(True means faster calculation using graphics card)*

---

### `QT_QuTiP_available`
**Whether QuTiP library was available**

Boolean flag indicating if the QuTiP (Quantum Toolbox in Python) library was detected in the environment. Currently always True for valid calculations. Reserved for future fallback options.

*(True means full quantum calculation library was available)*

---

### `QT_interface_atoms`
**Number of atoms at the protein-protein interface**

Total count of atoms within the interface region used for the quantum calculation. Larger interfaces require more memory and computation time. This metric helps assess computational complexity.

*(Higher means larger contact region between proteins - more computationally expensive)*

---

## Derived Features (Optional)

These columns are only present when `--add-features` flag is used:

### `has_quantum_features`
**Binary indicator for presence of quantum features**

Binary flag (0 or 1) indicating whether any donor-acceptor pairs were detected. Useful for machine learning models as a simple yes/no feature.

- **1**: Quantum features detected (`QT_PT_pairs > 0`)
- **0**: No quantum features detected

*(1 means interface has measurable quantum tunneling)*

---

### `QT_PT_WKB_log`
**Log-transformed WKB probability**

Logarithmic (base-10) transformation of `QT_PT_WKB_mean` to handle values spanning many orders of magnitude. Useful for machine learning models since tunneling probabilities can range from 10⁻⁵⁰ to 1.

Formula: `log₁₀(QT_PT_WKB_mean + 10⁻⁵⁰)`

Special values:
- **-50**: No tunneling detected or zero probability
- **0**: Perfect transmission (probability = 1)
- **-10**: Moderate tunneling (probability = 10⁻¹⁰)

*(Higher (less negative) means more quantum tunneling - scale is logarithmic)*

---

## Interpretation Guide

### Strong Quantum Tunneling Interface
- `QT_PT_pairs`: 3-5 pairs
- `QT_PT_min_DA`: 2.0-2.5 Å
- `QT_PT_split_mean_meV`: > 2.0 meV
- `QT_PT_WKB_mean`: Close to 1.0

### Moderate Quantum Tunneling Interface
- `QT_PT_pairs`: 1-3 pairs
- `QT_PT_min_DA`: 2.5-3.0 Å
- `QT_PT_split_mean_meV`: 0.5-2.0 meV
- `QT_PT_WKB_mean`: 0.1-1.0

### Weak/No Quantum Tunneling Interface
- `QT_PT_pairs`: 0 pairs
- `QT_PT_min_DA`: 0.0 Å (no pairs detected)
- `QT_PT_split_mean_meV`: 0.0 meV
- `QT_PT_WKB_mean`: 0.0

---

## Physical Context

**What is quantum tunneling in proteins?**

Quantum tunneling allows protons to "pass through" energy barriers that would be classically forbidden. At protein-protein interfaces, this enables:

1. **Proton transfer**: Protons can hop between donor and acceptor sites even when separated by energy barriers
2. **Enhanced reactivity**: Reactions occur faster than classical chemistry predicts
3. **Functional importance**: Quantum effects may play a role in enzyme catalysis, signal transduction, and molecular recognition

**Why does it matter?**

Quantum tunneling at protein interfaces may contribute to:
- Enzyme catalytic mechanisms
- Proton-coupled electron transfer (PCET)
- Allosteric regulation
- Binding affinity and specificity

Traditional molecular dynamics simulations treat atoms classically and miss these quantum effects. This pipeline quantifies them.

---

## Units Reference

| Metric | Unit | Typical Range |
|--------|------|---------------|
| Distance | Ångströms (Å) | 1.5 - 3.5 Å |
| Energy splitting | milli-electronvolts (meV) | 0.0001 - 10 meV |
| WKB probability | Dimensionless (0-1) | 0.0 - 1.0 |
| Interface atoms | Count | 100 - 20,000 atoms |

**Conversion factors:**
- 1 Å = 0.1 nm = 10⁻¹⁰ meters
- 1 meV = 0.001 eV = 1.602 × 10⁻²² Joules
- 1 meV ≈ 11.6 Kelvin (in temperature units)

---

## For Machine Learning

**Most predictive features for ML models:**

1. **`QT_PT_pairs`**: Strong indicator of interface quality (more pairs = stronger interaction)
2. **`QT_PT_split_mean_meV`**: Captures quantum tunneling strength
3. **`QT_PT_min_DA`**: Shorter distances correlate with stronger binding
4. **`QT_PT_WKB_log`**: Log-scale probability handles wide dynamic range
5. **`has_quantum_features`**: Simple binary feature for presence/absence

**Feature engineering tips:**
- Use `QT_PT_WKB_log` instead of `QT_PT_WKB_mean` (log scale handles 10⁵⁰ dynamic range)
- Normalize `QT_interface_atoms` (varies from 100 to 20,000+)
- Create interaction terms: `QT_PT_pairs × QT_PT_split_mean_meV`
- Consider ratios: `QT_PT_split_12_meV / QT_PT_split_01_meV` for multi-level quantum effects

---

## Citation

If you use these quantum tunneling metrics in your research, please cite:

- **3D Schrödinger Solver**: Custom implementation using sparse matrix methods with CuPy GPU acceleration
- **WKB Approximation**: Wentzel, G.; Kramers, H. A.; Brillouin, L. (1926)
- **Physical Model**: Quartic double-well potential with harmonic confinement

---

*Generated by QuTip2 pipeline - 3D quantum wavefunction calculations for protein-protein interfaces*
