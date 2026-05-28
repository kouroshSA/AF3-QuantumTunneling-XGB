#!/usr/bin/env python3
"""
add_quantum_features_to_af3_qutipwindow.py
------------------------------------------
Wrapper that runs the full Qubit1plus quantum-tunneling pipeline on a folder of
AlphaFold3 multimer predictions:

  1. Locates the CIF file for each interaction listed in the AF3 summary CSV.
  2. Runs extract_af_multimer_atomic_info.py to derive interface contacts.
  3. Runs compute_qtunneling_qutip_simulation_v4.py (sliding-window qubit
     simulation; charge-aware XXZ Hamiltonian) on those contacts.
  4. Merges the per-interaction QT features with the original AF3 summary and
     writes two CSVs: <output>.csv (AF3 + QT) and <output>_QT_only.csv.

See README.md for example invocations. Requires the helper scripts to be in
--scripts-dir (or alongside this wrapper).
"""
import os
import sys
import argparse
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
import subprocess

def resolve_script(script_name: str, scripts_dir: Path) -> str:
    cand1 = scripts_dir / script_name
    if cand1.exists():
        return str(cand1.resolve())
    here = Path(__file__).resolve().parent
    cand2 = here / script_name
    if cand2.exists():
        return str(cand2.resolve())
    return script_name

def find_cif_file(interaction_folder):
    pats = ['**/seed-1_sample-0/*_model.cif','**/*_model.cif','**/*.cif']
    for pat in pats:
        xs = list(Path(interaction_folder).glob(pat))
        if xs:
            return str(xs[0])
    return None

def run_extraction(cif_path, output_dir, contact_cutoff, scripts_dir: Path, verbose=False):
    extractor = resolve_script('extract_af_multimer_atomic_info.py', scripts_dir)
    if verbose:
        print(f"[extract] Using: {extractor}")
    cmd = [sys.executable, extractor,
           '--cif', cif_path, '--outdir', output_dir, '--contact-cutoff', str(contact_cutoff)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[extract] ERROR:\\n{r.stderr}")
        return False
    return True

def apply_distance_bias(contacts_csv, bias_value):
    if bias_value == 0:
        return
    try:
        df = pd.read_csv(contacts_csv)
        if not df.empty and 'distance' in df.columns:
            df['distance'] = df['distance'] + bias_value
            df = df[df['distance'] > 0]
            df.to_csv(contacts_csv, index=False)
    except pd.errors.EmptyDataError:
        pass

def pick_simulator(scripts_dir: Path, explicit_sim: str = None) -> str:
    if explicit_sim:
        return resolve_script(explicit_sim, scripts_dir)
    for name in ('compute_qtunneling_qutip_simulation_v4.py',
                 'compute_qtunneling_qutip_simulation_v3.py',
                 'compute_qtunneling_qutip_simulation_v2.py',
                 'compute_qtunneling_qutip_simulation.py'):
        cand = scripts_dir / name
        if cand.exists():
            return str(cand.resolve())
    return resolve_script('compute_qtunneling_qutip_simulation_v4.py', scripts_dir)

def run_quantum_sim(contacts_csv, out_csv, interaction_id,
                    qutip_dimension, grid_size, max_pairs, distance_bias,
                    window_size, neighbor_cutoff, J0, alpha, d0, Jmax,
                    tmax_ps, nt, scripts_dir: Path, backend: str, delta_zz: float,
                    simulator_name: str, use_charges: bool, charges_csv: str,
                    epsilon_r: float, salt_mM: float, gamma_charge: float,
                    beta_charge: float, charge_cutoff: float, pH: float, verbose=False):
    simulator = pick_simulator(scripts_dir, simulator_name)
    if verbose:
        print(f"[quantum] Using simulator: {simulator}")
    cmd = [sys.executable, simulator,
           '--contacts-csv', contacts_csv,
           '--out-csv', out_csv,
           '--interaction-id', interaction_id,
           '--dimension', qutip_dimension,
           '--grid-size', str(grid_size),
           '--max-pairs', str(max_pairs),
           '--distance-bias', str(distance_bias),
           '--window-size', str(window_size),
           '--neighbor-cutoff', str(neighbor_cutoff),
           '--J0', str(J0),
           '--alpha', str(alpha),
           '--d0', str(d0),
           '--Jmax', str(Jmax),
           '--tmax-ps', str(tmax_ps),
           '--backend', backend,
           '--delta-zz', str(delta_zz)]
    if nt is not None:
        cmd.extend(['--nt', str(nt)])
    if use_charges:
        cmd.append('--use-charges')
    if charges_csv:
        cmd.extend(['--charges-csv', charges_csv])
    cmd.extend(['--epsilon-r', str(epsilon_r),
                '--salt-mM', str(salt_mM),
                '--gamma-charge', str(gamma_charge),
                '--beta-charge', str(beta_charge),
                '--charge-cutoff', str(charge_cutoff),
                '--pH', str(pH)])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        print(f"[quantum] ERROR (exit {r.returncode}):\\nSTDOUT:\\n{r.stdout}\\nSTDERR:\\n{r.stderr}")
        return False
    return True

def process_interaction(interaction_name, input_folder, distance_bias, contact_cutoff,
                        verbose, qutip_dimension, grid_size, max_pairs,
                        window_size, neighbor_cutoff, J0, alpha, d0, Jmax,
                        tmax_ps, nt, scripts_dir: Path, backend: str, delta_zz: float, simulator_name: str,
                        use_charges: bool, charges_csv: str, epsilon_r: float, salt_mM: float,
                        gamma_charge: float, beta_charge: float, charge_cutoff: float, pH: float):
    interaction_path = Path(input_folder) / interaction_name
    if not interaction_path.exists():
        if verbose: print(f"Missing: {interaction_path}")
        return None
    cif_file = find_cif_file(interaction_path)
    if not cif_file:
        if verbose: print(f"No CIF for {interaction_name}")
        return None

    with tempfile.TemporaryDirectory() as tmp:
        if not run_extraction(cif_file, tmp, contact_cutoff, scripts_dir, verbose=verbose):
            return None
        contacts_csv = Path(tmp) / 'interface_contacts.csv'
        if contacts_csv.exists():
            apply_distance_bias(str(contacts_csv), distance_bias)
        out_csv = Path(tmp) / 'quantum_features.csv'
        if not run_quantum_sim(str(contacts_csv), str(out_csv), interaction_name,
                               qutip_dimension, grid_size, max_pairs, distance_bias,
                               window_size, neighbor_cutoff, J0, alpha, d0, Jmax,
                               tmax_ps, nt, scripts_dir, backend, delta_zz,
                               simulator_name, use_charges, charges_csv, epsilon_r, salt_mM,
                               gamma_charge, beta_charge, charge_cutoff, pH, verbose=verbose):
            return None
        if out_csv.exists():
            df = pd.read_csv(out_csv)
            if not df.empty:
                return df.iloc[0].to_dict()
    return None

def main():
    ap = argparse.ArgumentParser(description="Add qubit-simulation quantum features to AF3 summary (sliding windows).")
    ap.add_argument('--input-folder', required=True, help="Folder containing per-interaction AF3 outputs")
    ap.add_argument('--af3-csv', required=True, help="Summary CSV with Interaction column")
    ap.add_argument('--output-csv', required=True, help="Output CSV with merged quantum features")
    ap.add_argument('--distance-bias', type=float, default=0.0)
    ap.add_argument('--contact-cutoff', type=float, default=5.0)
    ap.add_argument('--verbose', action='store_true')
    # helper scripts location
    ap.add_argument('--scripts-dir', type=str, default=None,
                    help="Directory with helper scripts (extract_* and compute_qtunneling_*). Defaults to wrapper's folder.")
    # Quantum sim meta
    ap.add_argument('--qutip-dimension', type=str, default='2D', choices=['1D','2D','3D'])
    ap.add_argument('--grid-size', type=int, default=30)
    ap.add_argument('--max-pairs', type=int, default=3)
    # Sliding-window / H params / integration time
    ap.add_argument('--window-size', type=int, default=4)
    ap.add_argument('--neighbor-cutoff', type=float, default=4.0)
    ap.add_argument('--J0', type=float, default=0.05)
    ap.add_argument('--alpha', type=float, default=1.5)
    ap.add_argument('--d0', type=float, default=2.8)
    ap.add_argument('--Jmax', type=float, default=0.15)
    ap.add_argument('--tmax-ps', type=float, default=5.0)
    ap.add_argument('--nt', type=int, default=None)
    # Backend & 3D anisotropy
    ap.add_argument('--backend', type=str, default='numpy', choices=['numpy','cupy','qutip'])
    ap.add_argument('--delta-zz', type=float, default=0.5)
    # Simulator filename override
    ap.add_argument('--simulator', type=str, default=None)
    # Charge passthrough
    ap.add_argument('--use-charges', action='store_true', help='Enable charge-aware interactions in simulator')
    ap.add_argument('--charges-csv', type=str, default=None, help='CSV with chain, resseq, atom, charge')
    ap.add_argument('--epsilon-r', type=float, default=20.0)
    ap.add_argument('--salt-mM', type=float, default=150.0)
    ap.add_argument('--gamma-charge', type=float, default=1.0)
    ap.add_argument('--beta-charge', type=float, default=0.0)
    ap.add_argument('--charge-cutoff', type=float, default=8.0)
    ap.add_argument('--pH', type=float, default=7.4)

    args = ap.parse_args()

    if not Path(args.input_folder).exists():
        print(f"Error: input-folder not found: {args.input_folder}")
        sys.exit(1)
    if not Path(args.af3_csv).exists():
        print(f"Error: af3-csv not found: {args.af3_csv}")
        sys.exit(1)

    scripts_dir = Path(args.scripts_dir).resolve() if args.scripts_dir else Path(__file__).resolve().parent

    af3_df = pd.read_csv(args.af3_csv)
    qt_rows = []
    for _, row in af3_df.iterrows():
        inter = row['Interaction']
        if args.verbose: print(f"Processing {inter} ...")
        feat = process_interaction(inter, args.input_folder, args.distance_bias, args.contact_cutoff,
                                   args.verbose, args.qutip_dimension, args.grid_size, args.max_pairs,
                                   args.window_size, args.neighbor_cutoff, args.J0, args.alpha, args.d0, args.Jmax,
                                   args.tmax_ps, args.nt, scripts_dir, args.backend, args.delta_zz, args.simulator,
                                   args.use_charges, args.charges_csv, args.epsilon_r, args.salt_mM,
                                   args.gamma_charge, args.beta_charge, args.charge_cutoff, args.pH)
        if feat is None:
            feat = dict(Interaction=inter)
        qt_rows.append(feat)

    qt_df = pd.DataFrame(qt_rows)
    if 'Interaction' not in qt_df.columns:
        qt_df['Interaction'] = af3_df['Interaction']

    out_path = Path(args.output_csv)
    qt_only_path = out_path.with_name(out_path.stem + '_QT_only' + out_path.suffix)
    qt_df.to_csv(qt_only_path, index=False)

    merged = af3_df.merge(qt_df, on='Interaction', how='left', suffixes=('', ''))
    merged.to_csv(args.output_csv, index=False)

    print(f"Wrote merged: {args.output_csv}")
    print(f"Wrote QT-only: {qt_only_path}")

if __name__ == "__main__":
    main()
