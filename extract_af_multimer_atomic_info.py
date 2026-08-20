#!/usr/bin/env python3
"""
extract_af_multimer_atomic_info.py
----------------------------------
Parse AlphaFold (multimer/AF3) mmCIF structures and export:
  * atoms.csv             - all atoms with coordinates, B-factor, occupancy
  * residues.csv          - residue-level summaries with geometric centers
  * interface_contacts.csv - cross-chain heavy-atom contacts within --contact-cutoff

Prefers `gemmi` for parsing; falls back to Biopython when gemmi is missing.
Used as step 1 of the AF3 -> Quantum Tunneling -> XGBoost pipeline (called
either directly or via add_quantum_features_to_af3_qutipwindow.py).
"""
import os, sys, math, csv
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd

# Try gemmi first (fast, robust for mmCIF); fall back to Biopython if unavailable.
def _try_import(modname):
    try:
        __import__(modname)
        return True
    except Exception:
        return False

HAVE_GEMMI = _try_import("gemmi")
HAVE_BIO = _try_import("Bio.PDB")

if not (HAVE_GEMMI or HAVE_BIO):
    raise ImportError("Neither 'gemmi' nor 'biopython' is available. Please install one of them.")

# Utilities
def is_heavy_atom(atom_name: str) -> bool:
    # crude: non-H hydrogens start with 'H' usually
    return not atom_name.upper().startswith('H')

def _safe_float(x):
    try:
        return float(x)
    except Exception:
        return None

def parse_cif_with_gemmi(cif_path: str):
    import gemmi
    st = gemmi.read_structure(cif_path)
    atoms = []
    residues = {}
    for model_idx, model in enumerate(st):
        model_id = str(model_idx + 1)
        for chain in model:
            ch = chain.name
            for res in chain:
                resname = res.name
                # Residue id/seq
                # gemmi residue has .seqid.num and .seqid.icode
                resseq = res.seqid.num
                icode = res.seqid.icode.strip() if res.seqid.icode else ""
                # Gather residue-level accumulators
                res_key = (model_id, ch, resseq, icode, resname)
                if res_key not in residues:
                    residues[res_key] = dict(model_id=model_id, chain_id=ch, resseq=resseq, icode=icode, resname=resname,
                                             atom_count=0, x_sum=0.0, y_sum=0.0, z_sum=0.0, b_sum=0.0, b_cnt=0)
                for atom in res:
                    name = atom.name.strip()
                    x, y, z = atom.pos.x, atom.pos.y, atom.pos.z
                    b = atom.b_iso
                    occ = atom.occ
                    altloc = (atom.altloc or "").replace("\x00", "").strip()  # Boltz CIF: empty altloc == null byte
                    atoms.append(dict(model_id=model_id, chain_id=ch, resseq=resseq, icode=icode, resname=resname,
                                      atom_name=name, x=x, y=y, z=z, bfactor=b, occupancy=occ, altloc=altloc))
                    residues[res_key]['atom_count'] += 1
                    residues[res_key]['x_sum'] += x
                    residues[res_key]['y_sum'] += y
                    residues[res_key]['z_sum'] += z
                    if b is not None:
                        residues[res_key]['b_sum'] += b
                        residues[res_key]['b_cnt'] += 1
    # finalize residues
    residue_rows = []
    for (model_id, ch, resseq, icode, resname), acc in residues.items():
        cnt = acc['atom_count'] if acc['atom_count'] else 1
        x_mean = acc['x_sum']/cnt
        y_mean = acc['y_sum']/cnt
        z_mean = acc['z_sum']/cnt
        b_mean = (acc['b_sum']/acc['b_cnt']) if acc['b_cnt'] else None
        residue_rows.append(dict(model_id=model_id, chain_id=ch, resseq=resseq, icode=icode, resname=resname,
                                 center_x=x_mean, center_y=y_mean, center_z=z_mean, mean_bfactor=b_mean, atom_count=cnt))
    return atoms, residue_rows

def parse_cif_with_biopython(cif_path: str):
    # Minimal Biopython mmCIF parse
    from Bio.PDB.MMCIFParser import MMCIFParser
    parser = MMCIFParser(QUIET=True)
    structure_id = Path(cif_path).stem
    structure = parser.get_structure(structure_id, cif_path)
    atoms = []
    residues = {}
    for model in structure:
        model_id = str(model.id)
        for chain in model:
            ch = chain.id
            for res in chain:
                hetfield, resseq, icode = res.id
                if hetfield != " " and hetfield != "W":  # skip hetero (except water if you want include W)
                    pass  # We'll still include; AF3 typically has only protein; keep all to be safe.
                resname = res.get_resname()
                res_key = (model_id, ch, resseq, icode, resname)
                if res_key not in residues:
                    residues[res_key] = dict(model_id=model_id, chain_id=ch, resseq=resseq, icode=icode, resname=resname,
                                             atom_count=0, x_sum=0.0, y_sum=0.0, z_sum=0.0, b_sum=0.0, b_cnt=0)
                for atom in res:
                    name = atom.get_name().strip()
                    x, y, z = atom.coord
                    b = float(atom.get_bfactor())
                    occ = float(atom.get_occupancy()) if atom.get_occupancy() is not None else None
                    altloc = atom.get_altloc().strip() if hasattr(atom, "get_altloc") else ""
                    atoms.append(dict(model_id=model_id, chain_id=ch, resseq=resseq, icode=icode, resname=resname,
                                      atom_name=name, x=float(x), y=float(y), z=float(z), bfactor=b, occupancy=occ, altloc=altloc))
                    residues[res_key]['atom_count'] += 1
                    residues[res_key]['x_sum'] += float(x)
                    residues[res_key]['y_sum'] += float(y)
                    residues[res_key]['z_sum'] += float(z)
                    if b is not None:
                        residues[res_key]['b_sum'] += float(b)
                        residues[res_key]['b_cnt'] += 1
    # finalize residues
    residue_rows = []
    for (model_id, ch, resseq, icode, resname), acc in residues.items():
        cnt = acc['atom_count'] if acc['atom_count'] else 1
        x_mean = acc['x_sum']/cnt
        y_mean = acc['y_sum']/cnt
        z_mean = acc['z_sum']/cnt
        b_mean = (acc['b_sum']/acc['b_cnt']) if acc['b_cnt'] else None
        residue_rows.append(dict(model_id=model_id, chain_id=ch, resseq=resseq, icode=icode, resname=resname,
                                 center_x=x_mean, center_y=y_mean, center_z=z_mean, mean_bfactor=b_mean, atom_count=cnt))
    return atoms, residue_rows

def compute_cross_chain_contacts(atoms_df: pd.DataFrame, cutoff: float = 5.0, heavy_only: bool = True):
    # Build subset with heavy atoms if needed
    df = atoms_df.copy()
    if heavy_only:
        df = df[~df['atom_name'].str.upper().str.startswith('H')].copy()
    # split by chain
    # Use pairwise comparisons between distinct chains present
    chains = df['chain_id'].unique().tolist()
    rows = []
    # Precompute arrays per chain
    chain_data = {}
    for ch in chains:
        sub = df[df['chain_id'] == ch]
        coords = sub[['x','y','z']].values
        chain_data[ch] = (sub.reset_index(drop=True), coords)
    # Compare each pair of chains once
    for i in range(len(chains)):
        for j in range(i+1, len(chains)):
            A = chains[i]; B = chains[j]
            subA, cA = chain_data[A]
            subB, cB = chain_data[B]
            # brute-force but efficient enough for proteins (vectorized)
            # Compute distance matrix using broadcasting
            # d2_{mn} = ||cA[m]-cB[n]||^2
            # careful with memory; chunk if necessary
            chunk = 2000
            for s in range(0, len(subA), chunk):
                e = min(s+chunk, len(subA))
                a_coords = cA[s:e]
                # (e-s, 1, 3) - (1, lenB, 3) -> (e-s, lenB, 3)
                diff = a_coords[:, None, :] - cB[None, :, :]
                d2 = (diff**2).sum(axis=2)  # (e-s, lenB)
                within = d2 <= (cutoff**2)
                if within.any():
                    idxA, idxB = within.nonzero()
                    for k in range(len(idxA)):
                        ia = idxA[k]; ib = idxB[k]
                        ra = subA.iloc[s+ia]
                        rb = subB.iloc[ib]
                        dx = ra['x'] - rb['x']
                        dy = ra['y'] - rb['y']
                        dz = ra['z'] - rb['z']
                        dist = (dx*dx + dy*dy + dz*dz) ** 0.5
                        rows.append(dict(chainA=ra['chain_id'], resseqA=int(ra['resseq']), resnameA=ra['resname'], atomA=ra['atom_name'],
                                         chainB=rb['chain_id'], resseqB=int(rb['resseq']), resnameB=rb['resname'], atomB=rb['atom_name'],
                                         distance=dist))
    contacts_df = pd.DataFrame(rows)
    if not contacts_df.empty:
        contacts_df.sort_values('distance', inplace=True)
        contacts_df.reset_index(drop=True, inplace=True)
    return contacts_df

def main():
    import argparse
    ap = argparse.ArgumentParser(description="Extract atomic and interface information from AF3/AF2 mmCIF.")
    ap.add_argument("--cif", required=True, help="Path to mmCIF file (AF3 multimer).")
    ap.add_argument("--outdir", required=True, help="Output directory.")
    ap.add_argument("--contact-cutoff", type=float, default=5.0, help="Cross-chain heavy-atom contact cutoff in Å (default 5.0).")
    args = ap.parse_args()

    cif_path = args.cif
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if HAVE_GEMMI:
        atoms, residues = parse_cif_with_gemmi(cif_path)
    else:
        atoms, residues = parse_cif_with_biopython(cif_path)

    atoms_df = pd.DataFrame(atoms)
    residues_df = pd.DataFrame(residues)

    atoms_csv = outdir / "atoms.csv"
    residues_csv = outdir / "residues.csv"
    atoms_df.to_csv(atoms_csv, index=False)
    residues_df.to_csv(residues_csv, index=False)

    # Cross-chain contacts
    contacts_df = compute_cross_chain_contacts(atoms_df, cutoff=args.contact_cutoff, heavy_only=True)
    contacts_csv = outdir / "interface_contacts.csv"
    contacts_df.to_csv(contacts_csv, index=False)

    # Quick summary
    chains = atoms_df['chain_id'].unique().tolist()
    n_atoms = len(atoms_df)
    n_res = len(residues_df)
    n_contacts = len(contacts_df)

    # Interface residue sets based on any contact <= cutoff
    ifaceA = set()
    ifaceB = set()
    if not contacts_df.empty:
        for _, row in contacts_df.iterrows():
            ifaceA.add((row['chainA'], int(row['resseqA'])))
            ifaceB.add((row['chainB'], int(row['resseqB'])))
    summary = {
        "cif": str(cif_path),
        "chains": chains,
        "n_atoms": int(n_atoms),
        "n_residues": int(n_res),
        "contact_cutoff_A": args.contact_cutoff,
        "n_cross_chain_contacts": int(n_contacts),
        "n_interface_residues_chainwise": {
            "A_like": len(ifaceA),
            "B_like": len(ifaceB)
        }
    }
    with open(outdir / "summary.json", "w") as f:
        import json
        json.dump(summary, f, indent=2)

    print(f"Wrote: {atoms_csv}")
    print(f"Wrote: {residues_csv}")
    print(f"Wrote: {contacts_csv}")
    print(f"Wrote: {outdir / 'summary.json'}")

if __name__ == "__main__":
    main()
