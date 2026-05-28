#!/usr/bin/env python3
"""
compute_qtunneling_qutip_simulation_v4.py
-----------------------------------------
Sliding-window qubit simulation with:
  * 1D/2D (XX) and 3D (XXZ, Δ=--delta-zz)
  * NumPy / CuPy backends (GPU via --backend cupy), QuTiP fallback (--backend qutip)
  * Rich feature set for ML (transfer stats, entropy/purity stats, spectral bandwidth,
    coupling graph stats, timing features).
  * **NEW in v4**: Charge-aware interactions with electrostatic contributions

Outputs a SINGLE-ROW CSV per interaction.
"""
import os, sys, math, argparse
from pathlib import Path
import numpy as np
import pandas as pd

# Optional backends
try:
    import cupy as cp
    HAVE_CUPY = True
except Exception:
    HAVE_CUPY = False

try:
    import qutip as qt
    HAVE_QUTIP = True
except Exception:
    HAVE_QUTIP = False

hbar_eVs = 6.582119569e-16   # eV*s
k_e = 8.9875517923e9  # Coulomb constant in N⋅m²/C²
e_charge = 1.602176634e-19  # elementary charge in C
epsilon_0 = 8.8541878128e-12  # vacuum permittivity in F/m

# ---------- Charge handling ------------------------------------------------------
def load_charges_from_csv(charges_csv):
    """Load charges from CSV with columns: chain, resseq, atom, charge"""
    try:
        df = pd.read_csv(charges_csv)
        charge_dict = {}
        for _, row in df.iterrows():
            key = (str(row['chain']), int(row['resseq']), str(row['atom']))
            charge_dict[key] = float(row['charge'])
        return charge_dict
    except:
        return {}

def get_residue_charge_at_pH(resname, pH=7.4):
    """Estimate residue charge based on pH (simplified pKa model)"""
    pKa_dict = {
        'ASP': 3.9, 'GLU': 4.3, 'HIS': 6.0,
        'LYS': 10.5, 'ARG': 12.5, 'CYS': 8.3,
        'TYR': 10.1
    }
    charge_dict = {
        'ASP': -1, 'GLU': -1, 'HIS': +1,
        'LYS': +1, 'ARG': +1
    }

    if resname not in pKa_dict:
        return 0.0

    pKa = pKa_dict[resname]
    base_charge = charge_dict.get(resname, 0)

    if base_charge < 0:  # acidic
        # fraction deprotonated
        frac = 1.0 / (1.0 + 10**(pKa - pH))
        return base_charge * frac
    elif base_charge > 0:  # basic
        # fraction protonated
        frac = 1.0 / (1.0 + 10**(pH - pKa))
        return base_charge * frac
    return 0.0

def compute_debye_length_angstrom(salt_mM=150.0, T=300.0):
    """Compute Debye screening length in Angstroms"""
    # λ_D = sqrt(ε₀εᵣkT / (2NAe²I))
    # For salt_mM concentration
    epsilon_r = 78.5  # water at 300K
    k_B = 1.380649e-23  # J/K
    N_A = 6.02214076e23

    I = salt_mM * 1e-3 * N_A * 1e3  # ions/m³
    lambda_D = math.sqrt((epsilon_0 * epsilon_r * k_B * T) / (2 * N_A * e_charge**2 * I * 1e-3))
    return lambda_D * 1e10  # convert m to Angstroms

def coulomb_energy_eV(q1, q2, r_angstrom, epsilon_r=20.0, lambda_D_angstrom=None):
    """
    Compute Coulomb interaction energy in eV with optional Debye screening.
    q1, q2: charges in units of elementary charge
    r_angstrom: distance in Angstroms
    epsilon_r: relative permittivity
    lambda_D_angstrom: Debye screening length in Angstroms (None = no screening)
    """
    if r_angstrom <= 0:
        return 0.0

    r_m = r_angstrom * 1e-10  # convert to meters

    # U = k_e * q1 * q2 / (epsilon_r * r)
    U_joules = k_e * (q1 * e_charge) * (q2 * e_charge) / (epsilon_r * r_m)

    # Apply Debye screening if specified
    if lambda_D_angstrom is not None and lambda_D_angstrom > 0:
        screening = math.exp(-r_angstrom / lambda_D_angstrom)
        U_joules *= screening

    # Convert to eV
    U_eV = U_joules / e_charge
    return U_eV

# ---------- Shared interface heuristics ------------------------------------------
def barrier_from_DA(r_DA):
    b = max(0.0, 1.2*(r_DA - 2.5))
    b = min(b, 1.0)
    q0 = max(0.3, 1.2 - 0.3*(r_DA - 2.5))
    return b, q0

def is_donor(atom_name: str, resname: str) -> bool:
    a = atom_name.upper()
    return a.startswith('N') or a.startswith('O')

def is_acceptor(atom_name: str, resname: str) -> bool:
    a = atom_name.upper()
    return a.startswith('O') or a.startswith('N') or a.startswith('S')

def dist2J(d, J0=0.05, alpha=1.5, d0=2.8, Jmax=0.15):
    val = J0 * math.exp(-alpha * max(0.0, d - d0))
    return float(min(max(val, 0.0), Jmax))

# ---------- Sliding-window selection ---------------------------------------------
def select_DA_pairs(contacts_df, max_dist=3.4, topN=3):
    df = contacts_df.copy()
    df = df[df['distance'] <= max_dist].copy()
    keep = []
    for _, r in df.iterrows():
        A_d = is_donor(r['atomA'], r['resnameA'])
        B_a = is_acceptor(r['atomB'], r['resnameB'])
        B_d = is_donor(r['atomB'], r['resnameB'])
        A_a = is_acceptor(r['atomA'], r['resnameA'])
        if (A_d and B_a) or (B_d and A_a):
            keep.append(r)
    if not keep:
        return pd.DataFrame(columns=df.columns)
    cand = pd.DataFrame(keep).sort_values('distance').reset_index(drop=True)
    return cand.head(topN)

def build_window_atoms(pair_row, contacts_df, neighbor_cutoff=4.0, max_window=4):
    A = (pair_row['chainA'], int(pair_row['resseqA']), pair_row['atomA'])
    B = (pair_row['chainB'], int(pair_row['resseqB']), pair_row['atomB'])
    neighbors = []

    def same_site(row, site):
        return (row['chainA']==site[0] and int(row['resseqA'])==site[1] and row['atomA']==site[2]) or \
               (row['chainB']==site[0] and int(row['resseqB'])==site[1] and row['atomB']==site[2])

    maskA = contacts_df.apply(lambda r: same_site(r, A), axis=1)
    maskB = contacts_df.apply(lambda r: same_site(r, B), axis=1)
    local = contacts_df[maskA | maskB].copy()
    local = local[local['distance'] <= neighbor_cutoff].copy()
    local = local.sort_values('distance')

    def other_site(row, site):
        if row['chainA']==site[0] and int(row['resseqA'])==site[1] and row['atomA']==site[2]:
            return (row['chainB'], int(row['resseqB']), row['atomB'], row['resnameB'])
        else:
            return (row['chainA'], int(row['resseqA']), row['atomA'], row['resnameA'])

    used = set([(A[0],A[1],A[2]), (B[0],B[1],B[2])])
    for _, r in local.iterrows():
        nbA = other_site(r, A)
        nbB = other_site(r, B)
        for nb in (nbA, nbB):
            core = (nb[0], nb[1], nb[2])
            if core not in used:
                neighbors.append(nb)
                used.add(core)
        if len(used) >= max_window:
            break

    qubits = [(A[0], A[1], A[2], pair_row['resnameA']), (B[0], B[1], B[2], pair_row['resnameB'])]
    for nb in neighbors:
        qubits.append(nb)
        if len(qubits) >= max_window:
            break
    return qubits

# ---------- Utility: state reductions & metrics ----------------------------------
def reduced_rho_2q_from_state(psi, n, xp):
    """Reduced density of qubits (0,1) using an environment trace via einsum."""
    if n < 2:
        raise ValueError("Need at least 2 qubits for D–A reduction")
    R = -1
    psi3 = psi.reshape(2, 2, R)
    rho = xp.einsum('abr,cdr->abcd', psi3, psi3.conj())
    rho2 = rho.reshape(4,4)
    return rho2

def two_qubit_concurrence(rho, xp):
    sy = xp.array([[0, -1j],[1j, 0]], dtype=complex)
    YY = xp.kron(sy, sy)
    rho_tilde = YY @ rho.conj() @ YY
    R = rho @ rho_tilde
    if xp.__name__ == 'cupy':
        R_cpu = xp.asnumpy(R)
        evals = np.linalg.eigvals(R_cpu)
        evals = np.sort(np.real(evals))[::-1]
        sqrt_e = np.sqrt(np.maximum(evals, 0.0))
    else:
        evals = xp.linalg.eigvals(R)
        evals = xp.sort(xp.real(evals))[::-1]
        sqrt_e = xp.sqrt(xp.maximum(evals, 0.0))
    C = max(0.0, float(sqrt_e[0] - sqrt_e[1] - sqrt_e[2] - sqrt_e[3]))
    return C

def entropy_vn(rho, xp, base=2):
    evals = xp.linalg.eigvalsh(rho)
    evals = xp.clip(evals.real, 1e-16, 1.0)
    if base==2:
        return float(-(evals * (xp.log(evals)/np.log(2))).sum())
    else:
        return float(-(evals * xp.log(evals)).sum())

# ---------- Backend: dense evolution with NumPy / CuPy ---------------------------
def build_paulis(xp):
    sx = xp.array([[0,1],[1,0]], dtype=complex)
    sy = xp.array([[0,-1j],[1j,0]], dtype=complex)
    sz = xp.array([[1,0],[0,-1]], dtype=complex)
    id2 = xp.eye(2, dtype=complex)
    return sx, sy, sz, id2

def kronN(ops, xp):
    out = ops[0]
    for k in range(1, len(ops)):
        out = xp.kron(out, ops[k])
    return out

def op_on_qubit(pauli, i, n, id2, xp):
    ops = [id2]*n
    ops[i] = pauli
    return kronN(ops, xp)

def build_H_xxz(n, eps, J, deltaZZ, xp):
    sx, sy, sz, id2 = build_paulis(xp)
    H = xp.zeros((2**n, 2**n), dtype=complex)
    for i in range(n):
        H += 0.5*eps[i] * op_on_qubit(sz, i, n, id2, xp)
    for i in range(n):
        for j in range(i+1, n):
            Jij = J[i,j]
            if Jij != 0.0:
                H += 0.5*Jij*(op_on_qubit(sx,i,n,id2,xp) @ op_on_qubit(sx,j,n,id2,xp) +
                              op_on_qubit(sy,i,n,id2,xp) @ op_on_qubit(sy,j,n,id2,xp))
                if deltaZZ != 0.0:
                    H += 0.5*Jij*deltaZZ*(op_on_qubit(sz,i,n,id2,xp) @ op_on_qubit(sz,j,n,id2,xp))
    return H

def evolve_dense(H, psi0, times, xp):
    E, V = xp.linalg.eigh(H)
    Vinv = V.conj().T
    psi0_e = Vinv @ psi0
    states = []
    for t in times:
        phase = xp.exp(-1j * E * (t / hbar_eVs))
        psi_t = V @ (phase * psi0_e)
        states.append(psi_t)
    return states, E

# ---------- Window simulation ----------------------------------------------------
def simulate_window_backend(pair_row, contacts_df, window_size, neighbor_cutoff,
                            J0, alpha, d0, Jmax, tmax_ps, nt, dimension, backend, deltaZZ,
                            use_charges=False, charge_dict=None, epsilon_r=20.0,
                            lambda_D_angstrom=None, gamma_charge=1.0, beta_charge=0.0,
                            charge_cutoff=8.0, pH=7.4):
    xp = np
    GPU_used = False
    if backend == 'cupy' and HAVE_CUPY:
        xp = cp; GPU_used = True
    elif backend == 'qutip' and HAVE_QUTIP:
        xp = None

    qubits = build_window_atoms(pair_row, contacts_df, neighbor_cutoff=neighbor_cutoff, max_window=window_size)
    n = len(qubits)

    r_DA = float(pair_row['distance'])
    barrier_eV, _ = barrier_from_DA(r_DA)
    eps = [+barrier_eV/2.0, -barrier_eV/2.0] + [0.0]*(n-2)

    # Assign charges to qubits if requested
    charges = [0.0] * n
    if use_charges and charge_dict is not None:
        for i, q in enumerate(qubits):
            site_key = (q[0], int(q[1]), q[2])
            if site_key in charge_dict:
                charges[i] = charge_dict[site_key]
            else:
                # Fallback to residue-level charge
                charges[i] = get_residue_charge_at_pH(q[3], pH=pH)

    def site_id(q):
        return (q[0], int(q[1]), q[2])
    sites = [site_id(q) for q in qubits]
    idx_rows = contacts_df.copy()

    def site_pair_distance(sa, sb, default=None):
        mask = (
            ((idx_rows['chainA']==sa[0]) & (idx_rows['resseqA']==sa[1]) & (idx_rows['atomA']==sa[2]) &
             (idx_rows['chainB']==sb[0]) & (idx_rows['resseqB']==sb[1]) & (idx_rows['atomB']==sb[2]))
            |
            ((idx_rows['chainA']==sb[0]) & (idx_rows['resseqA']==sb[1]) & (idx_rows['atomA']==sb[2]) &
             (idx_rows['chainB']==sa[0]) & (idx_rows['resseqB']==sa[1]) & (idx_rows['atomB']==sa[2]))
        )
        sub = idx_rows[mask]
        if len(sub)==0:
            return default
        return float(sub['distance'].min())

    J = np.zeros((n, n), dtype=float)
    degrees = np.zeros(n, dtype=int)

    for i in range(n):
        for j in range(i+1, n):
            dij = site_pair_distance(sites[i], sites[j], default=r_DA+0.5)

            # Base coupling from distance
            Jij = dist2J(dij, J0=J0, alpha=alpha, d0=d0, Jmax=Jmax)

            # Add charge contribution if enabled
            if use_charges and dij <= charge_cutoff:
                qi = charges[i]
                qj = charges[j]
                if abs(qi) > 1e-6 and abs(qj) > 1e-6:
                    U_coulomb = coulomb_energy_eV(qi, qj, dij, epsilon_r=epsilon_r,
                                                   lambda_D_angstrom=lambda_D_angstrom)
                    # Modulate coupling: attractive charges increase coupling, repulsive decrease it
                    # J_eff = J_base * (1 + γ * tanh(β * U_coulomb))
                    charge_modulation = gamma_charge * math.tanh(beta_charge * U_coulomb)
                    Jij = Jij * (1.0 + charge_modulation)
                    Jij = max(0.0, min(Jij, Jmax))  # Keep within bounds

            if Jij != 0.0:
                J[i,j] = J[j,i] = Jij
                degrees[i] += 1; degrees[j] += 1

    # Add charge contributions to on-site energies
    if use_charges:
        for i in range(n):
            qi = charges[i]
            if abs(qi) > 1e-6:
                # Self-energy and local field effects (simplified)
                # This is a crude approximation - in reality would need full field
                local_field_energy = 0.0
                for j in range(n):
                    if i != j:
                        qj = charges[j]
                        dij = site_pair_distance(sites[i], sites[j], default=10.0)
                        if abs(qj) > 1e-6 and dij <= charge_cutoff:
                            local_field_energy += coulomb_energy_eV(qi, qj, dij, epsilon_r=epsilon_r,
                                                                     lambda_D_angstrom=lambda_D_angstrom)
                eps[i] += 0.5 * local_field_energy  # Factor of 0.5 to avoid double counting

    deltaZZ_eff = 0.0 if dimension in ('1D','2D') else deltaZZ
    nt = max(50, int(nt))
    times = np.linspace(0.0, tmax_ps*1e-12, nt)

    if backend in ('numpy','cupy'):
        H = build_H_xxz(n, eps, J, deltaZZ_eff, xp)
        states, evals = evolve_dense(H, build_initial_state(n, xp), times, xp)
        gap_meV = 1000.0*float((evals[1]-evals[0]).real)
        bandwidth_meV = 1000.0*float((evals.max().real - evals.min().real))
        spacings = np.diff(np.sort(evals.real))
        mean_spacing_meV = 1000.0*float(np.mean(spacings)) if spacings.size>0 else np.nan

        purities, entropies, concs, p_transfer = [], [], [], []
        for st in states:
            psiR = st.reshape((2,)*n)
            P1 = float((np.abs(psiR[:,1,...])**2).sum().real)
            rho2 = reduced_rho_2q_from_state(st, n, xp)
            purity = float((rho2 @ rho2).trace().real)
            S = entropy_vn(rho2, xp, base=2)
            C = two_qubit_concurrence(rho2, xp)
            purities.append(purity); entropies.append(S); concs.append(C); p_transfer.append(P1)

        dt = float(times[1]-times[0]) if len(times)>1 else 0.0
        auc = float(np.trapz(p_transfer, times))
        t_max_transfer = float(times[int(np.nanargmax(p_transfer))])*1e12 if len(p_transfer)>0 else np.nan

        features = dict(
            gap_meV=float(gap_meV),
            bandwidth_meV=float(bandwidth_meV),
            mean_spacing_meV=float(mean_spacing_meV),
            mean_purity=float(np.nanmean(purities)),
            min_purity=float(np.nanmin(purities)),
            mean_entropy=float(np.nanmean(entropies)),
            max_entropy=float(np.nanmax(entropies)),
            std_entropy=float(np.nanstd(entropies)),
            max_concurrence=float(np.nanmax(concs)),
            mean_concurrence=float(np.nanmean(concs)),
            max_transfer_prob=float(np.nanmax(p_transfer)),
            mean_transfer_prob=float(np.nanmean(p_transfer)),
            std_transfer_prob=float(np.nanstd(p_transfer)),
            auc_transfer_prob_s=float(auc),
            t_of_max_transfer_ps=float(t_max_transfer),
            window_qubits=n,
            r_DA=float(r_DA),
            GPU_used=GPU_used,
            J_mean=float(np.mean(J[J>0])) if (J>0).any() else 0.0,
            J_max=float(np.max(J)) if (J>0).any() else 0.0,
            deg_mean=float(np.mean(degrees)),
            deg_max=int(np.max(degrees)) if len(degrees)>0 else 0,
        )
        return features

    elif backend == 'qutip' and HAVE_QUTIP:
        def xx_hamiltonian(num_qubits, eps_list, J_matrix, deltaZZ):
            sx = [qt.sigmax() if k==i else qt.qeye(2) for i in range(num_qubits) for k in range(num_qubits)]
            sy = [qt.sigmay() if k==i else qt.qeye(2) for i in range(num_qubits) for k in range(num_qubits)]
            sz = [qt.sigmaz() if k==i else qt.qeye(2) for i in range(num_qubits) for k in range(num_qubits)]
            def op_at(pauli_ops, i):
                out = pauli_ops[i*num_qubits]
                for k in range(1, num_qubits):
                    out = qt.tensor(out, pauli_ops[i*num_qubits + k])
                return out
            H = 0
            for i in range(num_qubits):
                H += 0.5 * eps_list[i] * op_at(sz, i)
            for i in range(num_qubits):
                for j in range(i+1, num_qubits):
                    Jij = J_matrix[i,j]
                    if Jij != 0.0:
                        H += 0.5 * Jij * (op_at(sx, i) * op_at(sx, j) + op_at(sy, i) * op_at(sy, j))
                        if deltaZZ != 0.0:
                            H += 0.5 * Jij * deltaZZ * (op_at(sz, i) * op_at(sz, j))
            return H

        deltaZZ_eff = 0.0 if dimension in ('1D','2D') else deltaZZ
        H = xx_hamiltonian(n, eps, J, deltaZZ_eff)
        evals = H.eigenenergies()
        times = np.linspace(0.0, tmax_ps*1e-12, nt)
        ket1 = qt.basis(2,1); ket0 = qt.basis(2,0)
        psi0 = qt.tensor([ket1, ket0] + [ket0]*(n-2))
        result = qt.sesolve(H, psi0, times, e_ops=None)

        purities=[]; entropies=[]; concs=[]; p_transfer=[]
        proj1 = qt.basis(2,1) * qt.basis(2,1).dag()
        P_op = qt.tensor([proj1, qt.qeye(2)] + [qt.qeye(2)]*(n-2))
        for st in result.states:
            rho = st*st.dag()
            r2 = rho.ptrace([0,1])
            purity = float((r2*r2).tr())
            S = float(qt.entropy_vn(r2, base=2))
            C = float(qt.concurrence(r2))
            P1 = float((st.dag()*P_op*st).full().real.squeeze())
            purities.append(purity); entropies.append(S); concs.append(C); p_transfer.append(P1)

        gap_meV = 1000.0*float(evals[1]-evals[0])
        bandwidth_meV = 1000.0*float((max(evals)-min(evals)).real)
        spacings = np.diff(np.sort(np.real(evals)))
        mean_spacing_meV = 1000.0*float(np.mean(spacings)) if spacings.size>0 else np.nan
        auc = float(np.trapz(p_transfer, times))
        t_max_transfer = float(times[int(np.nanargmax(p_transfer))])*1e12 if len(p_transfer)>0 else np.nan

        features = dict(
            gap_meV=float(gap_meV),
            bandwidth_meV=float(bandwidth_meV),
            mean_spacing_meV=float(mean_spacing_meV),
            mean_purity=float(np.nanmean(purities)),
            min_purity=float(np.nanmin(purities)),
            mean_entropy=float(np.nanmean(entropies)),
            max_entropy=float(np.nanmax(entropies)),
            std_entropy=float(np.nanstd(entropies)),
            max_concurrence=float(np.nanmax(concs)),
            mean_concurrence=float(np.nanmean(concs)),
            max_transfer_prob=float(np.nanmax(p_transfer)),
            mean_transfer_prob=float(np.nanmean(p_transfer)),
            std_transfer_prob=float(np.nanstd(p_transfer)),
            auc_transfer_prob_s=float(auc),
            t_of_max_transfer_ps=float(t_max_transfer),
            window_qubits=n,
            r_DA=float(r_DA),
            GPU_used=False,
            J_mean=float(np.mean(J[J>0])) if (J>0).any() else 0.0,
            J_max=float(np.max(J)) if (J>0).any() else 0.0,
            deg_mean=float(np.mean((J>0).sum(axis=1))),
            deg_max=int(np.max((J>0).sum(axis=1))) if n>0 else 0,
        )
        return features
    else:
        raise RuntimeError("Requested backend not available.")

def build_initial_state(n, xp):
    ket1 = xp.array([0,1], dtype=complex)
    ket0 = xp.array([1,0], dtype=complex)
    state = ket1
    for _ in range(n-1):
        state = xp.kron(state, ket0)
    return state

# ---------- Main -----------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Qubit tunneling features (sliding windows) with GPU/3D/charge options - v4.")
    p.add_argument('--contacts-csv', required=True)
    p.add_argument('--out-csv', required=True)
    p.add_argument('--interaction-id', default=None)
    p.add_argument('--dimension', default='2D', choices=['1D','2D','3D'])
    p.add_argument('--grid-size', type=int, default=30)
    p.add_argument('--max-pairs', type=int, default=3)
    p.add_argument('--distance-bias', type=float, default=0.0)
    # Window / physics
    p.add_argument('--window-size', type=int, default=4)
    p.add_argument('--neighbor-cutoff', type=float, default=4.0)
    p.add_argument('--J0', type=float, default=0.05)
    p.add_argument('--alpha', type=float, default=1.5)
    p.add_argument('--d0', type=float, default=2.8)
    p.add_argument('--Jmax', type=float, default=0.15)
    p.add_argument('--delta-zz', type=float, default=0.5, help='Anisotropy for 3D (XXZ)')
    p.add_argument('--tmax-ps', type=float, default=5.0)
    p.add_argument('--nt', type=int, default=None)
    p.add_argument('--backend', type=str, default='numpy', choices=['numpy','cupy','qutip'])
    # Charge parameters (NEW in v4)
    p.add_argument('--use-charges', action='store_true', help='Enable charge-aware interactions')
    p.add_argument('--charges-csv', type=str, default=None, help='CSV with chain, resseq, atom, charge')
    p.add_argument('--epsilon-r', type=float, default=20.0, help='Relative permittivity')
    p.add_argument('--salt-mM', type=float, default=150.0, help='Salt concentration in mM')
    p.add_argument('--gamma-charge', type=float, default=1.0, help='Charge coupling modulation strength')
    p.add_argument('--beta-charge', type=float, default=0.0, help='Charge coupling modulation exponent')
    p.add_argument('--charge-cutoff', type=float, default=8.0, help='Distance cutoff for charge interactions (Å)')
    p.add_argument('--pH', type=float, default=7.4, help='pH for residue charge estimation')
    args = p.parse_args()

    # Load charges if requested
    charge_dict = None
    lambda_D = None
    if args.use_charges:
        if args.charges_csv:
            charge_dict = load_charges_from_csv(args.charges_csv)
        else:
            charge_dict = {}  # Will use pH-based estimates
        lambda_D = compute_debye_length_angstrom(salt_mM=args.salt_mM)

    # Load contacts
    try:
        df = pd.read_csv(args.contacts_csv)
    except pd.errors.EmptyDataError:
        df = pd.DataFrame()

    if not df.empty and args.distance_bias != 0.0 and 'distance' in df.columns:
        df['distance'] = df['distance'] + args.distance_bias
        df = df[df['distance'] > 0]

    def empty_row():
        return dict(
            Interaction=args.interaction_id or Path(args.contacts_csv).parent.name,
            QT_PT_pairs=0,
            QT_PT_min_DA=np.nan,
            QT_PT_split_min_meV=np.nan,
            QT_PT_split_mean_meV=np.nan,
            QT_PT_split_01_meV=np.nan,
            QT_PT_split_12_meV=np.nan,
            QT_PT_split_23_meV=np.nan,
            QT_PT_WKB_mean=np.nan,
            QT_2D_used=(args.dimension=='2D'),
            QT_3D_used=(args.dimension=='3D'),
            QT_GPU_used=(args.backend=='cupy' and HAVE_CUPY),
            QT_QuTiP_available=HAVE_QUTIP,
            QT_simulation_dimension=args.dimension,
            QT_grid_size=args.grid_size,
            QT_n_states=6,
            QT_distance_bias=args.distance_bias,
            QT_mean_purity=np.nan,
            QT_min_purity=np.nan,
            QT_mean_entropy=np.nan,
            QT_max_entropy=np.nan,
            QT_std_entropy=np.nan,
            QT_max_concurrence=np.nan,
            QT_mean_concurrence=np.nan,
            QT_max_transfer_prob=np.nan,
            QT_mean_transfer_prob=np.nan,
            QT_std_transfer_prob=np.nan,
            QT_auc_transfer_prob_s=np.nan,
            QT_t_of_max_transfer_ps=np.nan,
            QT_bandwidth_meV=np.nan,
            QT_mean_spacing_meV=np.nan,
            QT_J_mean=np.nan,
            QT_J_max=np.nan,
            QT_deg_mean=np.nan,
            QT_deg_max=np.nan,
        )

    if df.empty:
        pd.DataFrame([empty_row()]).to_csv(args.out_csv, index=False)
        return 0

    pairs = select_DA_pairs(df, max_dist=3.4, topN=args.max_pairs)
    if pairs.empty:
        pd.DataFrame([empty_row()]).to_csv(args.out_csv, index=False)
        return 0

    nt = args.nt if args.nt is not None else max(50, int(args.grid_size))

    # Aggregate across windows
    collect = []
    min_DA = float(pairs['distance'].min()) if 'distance' in pairs.columns else np.nan
    for _, r in pairs.iterrows():
        feats = simulate_window_backend(
            r, df, window_size=max(2,args.window_size), neighbor_cutoff=args.neighbor_cutoff,
            J0=args.J0, alpha=args.alpha, d0=args.d0, Jmax=args.Jmax,
            tmax_ps=args.tmax_ps, nt=nt, dimension=args.dimension, backend=args.backend, deltaZZ=args.delta_zz,
            use_charges=args.use_charges, charge_dict=charge_dict, epsilon_r=args.epsilon_r,
            lambda_D_angstrom=lambda_D, gamma_charge=args.gamma_charge, beta_charge=args.beta_charge,
            charge_cutoff=args.charge_cutoff, pH=args.pH
        )
        collect.append(feats)

    def agg(key, fn):
        vals = [x[key] for x in collect if (x.get(key) is not None)]
        if len(vals)==0: return np.nan
        return fn(vals)

    row = dict(
        Interaction=args.interaction_id or Path(args.contacts_csv).parent.name,
        QT_PT_pairs=int(len(collect)),
        QT_PT_min_DA=float(min_DA),
        QT_PT_split_min_meV=float(agg('gap_meV', np.nanmin)),
        QT_PT_split_mean_meV=float(agg('gap_meV', np.nanmean)),
        QT_PT_split_01_meV=float(agg('gap_meV', np.nanmean)),
        QT_PT_split_12_meV=np.nan,
        QT_PT_split_23_meV=np.nan,
        QT_PT_WKB_mean=np.nan,
        QT_2D_used=(args.dimension=='2D'),
        QT_3D_used=(args.dimension=='3D'),
        QT_GPU_used=(args.backend=='cupy' and HAVE_CUPY),
        QT_QuTiP_available=HAVE_QUTIP,
        QT_simulation_dimension=args.dimension,
        QT_grid_size=args.grid_size,
        QT_n_states=6,
        QT_distance_bias=args.distance_bias,
        QT_mean_purity=float(agg('mean_purity', np.nanmean)),
        QT_min_purity=float(agg('min_purity', np.nanmin)),
        QT_mean_entropy=float(agg('mean_entropy', np.nanmean)),
        QT_max_entropy=float(agg('max_entropy', np.nanmax)),
        QT_std_entropy=float(agg('std_entropy', np.nanmean)),
        QT_max_concurrence=float(agg('max_concurrence', np.nanmax)),
        QT_mean_concurrence=float(agg('mean_concurrence', np.nanmean)),
        QT_max_transfer_prob=float(agg('max_transfer_prob', np.nanmax)),
        QT_mean_transfer_prob=float(agg('mean_transfer_prob', np.nanmean)),
        QT_std_transfer_prob=float(agg('std_transfer_prob', np.nanmean)),
        QT_auc_transfer_prob_s=float(agg('auc_transfer_prob_s', np.nanmean)),
        QT_t_of_max_transfer_ps=float(agg('t_of_max_transfer_ps', np.nanmean)),
        QT_bandwidth_meV=float(agg('bandwidth_meV', np.nanmean)),
        QT_mean_spacing_meV=float(agg('mean_spacing_meV', np.nanmean)),
        QT_J_mean=float(agg('J_mean', np.nanmean)),
        QT_J_max=float(agg('J_max', np.nanmax)),
        QT_deg_mean=float(agg('deg_mean', np.nanmean)),
        QT_deg_max=float(agg('deg_max', np.nanmax)),
    )
    pd.DataFrame([row]).to_csv(args.out_csv, index=False)
    return 0

if __name__ == "__main__":
    sys.exit(main())
