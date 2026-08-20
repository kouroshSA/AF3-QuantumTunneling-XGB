#!/usr/bin/env python3
"""
AlphaFold3 Multimer Interaction Confidence Analyzer
Analyzes all protein interactions in a destination folder containing AlphaFold3 multimer predictions.

Example:
$ python AF3_alphafold_interaction_analyzer.py /path/to/alphafold3_output

"""

import json
import numpy as np
import glob
import os
import sys
import argparse
import csv
from pathlib import Path

def load_json(json_file):
    """Load JSON file."""
    with open(json_file, 'r') as f:
        data = json.load(f)
    return data

def get_chain_info_af3(confidences_file):
    """Extract chain information from AF3 confidences.json."""
    try:
        data = load_json(confidences_file)

        # Get chain IDs from token_chain_ids
        if 'token_chain_ids' in data:
            chain_ids = data['token_chain_ids']
            unique_chains = list(set(chain_ids))
            n_chains = len(unique_chains)

            # Calculate chain lengths
            chain_lengths = []
            for chain_id in unique_chains:
                chain_length = chain_ids.count(chain_id)
                chain_lengths.append(chain_length)

            return n_chains, chain_lengths
    except Exception as e:
        print(f"Error getting chain info: {e}")
        return None, None

def extract_metrics_af3(summary_file, confidences_file):
    """Extract all relevant metrics from AlphaFold3 output files."""

    # Load summary confidences
    summary_data = load_json(summary_file)

    # Load detailed confidences for pLDDT
    conf_data = load_json(confidences_file)

    # Get pLDDT scores
    plddt_scores = conf_data.get('atom_plddts', [])
    avg_plddt = np.mean(plddt_scores) if plddt_scores else None

    # Get multimer-specific metrics from summary
    ptm = summary_data.get('ptm', None)
    iptm = summary_data.get('iptm', None)
    ranking_score = summary_data.get('ranking_score', None)

    # Get PAE if available
    mean_pae = None
    if 'pae' in conf_data:
        pae_matrix = conf_data['pae']
        if pae_matrix:
            # PAE is a 2D matrix, flatten and calculate mean
            mean_pae = np.mean([item for sublist in pae_matrix for item in sublist])

    # Get additional metrics
    fraction_disordered = summary_data.get('fraction_disordered', None)
    has_clash = summary_data.get('has_clash', None)

    # Get chain-specific metrics
    chain_iptm = summary_data.get('chain_iptm', [])
    chain_ptm = summary_data.get('chain_ptm', [])

    return {
        'avg_plddt': avg_plddt,
        'ptm': ptm,
        'iptm': iptm,
        'ranking_score': ranking_score,
        'min_plddt': min(plddt_scores) if plddt_scores else None,
        'max_plddt': max(plddt_scores) if plddt_scores else None,
        'mean_pae': mean_pae,
        'fraction_disordered': fraction_disordered,
        'has_clash': has_clash,
        'chain_iptm': chain_iptm,
        'chain_ptm': chain_ptm
    }

def categorize_confidence(iptm):
    """Categorize interaction confidence based on ipTM score."""
    if iptm is None:
        return "Unknown", "❓"
    elif iptm > 0.8:
        return "Strong", "✓✓✓"
    elif iptm > 0.6:
        return "Moderate", "✓✓"
    elif iptm > 0.4:
        return "Weak", "✓"
    else:
        return "Very Weak/None", "✗"

def analyze_single_interaction_af3(interaction_dir, interaction_name):
    """Analyze a single protein-protein interaction directory for AF3."""

    # Look for the nested directory structure
    # Try several possible patterns:
    # 1. multimer_pair_0000/pair_0000
    # 2. pair_0000/1-ivenn_96_p0.995_pair_0000
    # 3. Any single subdirectory

    nested_name = interaction_name.replace('multimer_', '')
    nested_dir = os.path.join(interaction_dir, nested_name)

    if os.path.exists(nested_dir):
        working_dir = nested_dir
    else:
        # Look for any subdirectory that might contain the results
        subdirs = [d for d in os.listdir(interaction_dir)
                   if os.path.isdir(os.path.join(interaction_dir, d))]
        if len(subdirs) == 1:
            # If there's exactly one subdirectory, use it
            working_dir = os.path.join(interaction_dir, subdirs[0])
        else:
            working_dir = interaction_dir

    # Collect all predictions
    all_predictions = []

    # First, check for the main model (without seed/sample)
    # Try exact match first
    main_summary = os.path.join(working_dir, f"{nested_name}_summary_confidences.json")
    main_conf = os.path.join(working_dir, f"{nested_name}_confidences.json")

    if os.path.exists(main_summary) and os.path.exists(main_conf):
        metrics = extract_metrics_af3(main_summary, main_conf)
        metrics['model'] = 'main_model'
        all_predictions.append(metrics)
    else:
        # Try finding files with glob pattern (for cases like 1-ivenn_96_p0.995_pair_0001)
        summary_files = glob.glob(os.path.join(working_dir, '*_summary_confidences.json'))
        conf_files = glob.glob(os.path.join(working_dir, '*_confidences.json'))
        # Filter out files in seed directories
        summary_files = [f for f in summary_files if 'seed-' not in f]
        conf_files = [f for f in conf_files if 'seed-' not in f and 'summary' not in f]

        if summary_files and conf_files:
            metrics = extract_metrics_af3(summary_files[0], conf_files[0])
            metrics['model'] = 'main_model'
            all_predictions.append(metrics)

    # Then find all seed/sample directories
    sample_dirs = glob.glob(os.path.join(working_dir, 'seed-*_sample-*'))

    for sample_dir in sample_dirs:
        sample_name = os.path.basename(sample_dir)

        # Find summary and confidence files
        summary_files = glob.glob(os.path.join(sample_dir, '*_summary_confidences.json'))
        conf_files = glob.glob(os.path.join(sample_dir, '*_confidences.json'))

        # Filter out summary files
        conf_files = [f for f in conf_files if 'summary' not in f]

        if summary_files and conf_files:
            metrics = extract_metrics_af3(summary_files[0], conf_files[0])
            metrics['model'] = sample_name
            all_predictions.append(metrics)

    # If we also have a ranking scores CSV, load it
    ranking_csv = os.path.join(working_dir, f"{nested_name}_ranking_scores.csv")
    if not os.path.exists(ranking_csv):
        # Try to find any ranking scores CSV
        ranking_csvs = glob.glob(os.path.join(working_dir, '*_ranking_scores.csv'))
        if ranking_csvs:
            ranking_csv = ranking_csvs[0]

    if os.path.exists(ranking_csv):
        with open(ranking_csv, 'r') as f:
            reader = csv.DictReader(f)
            ranking_data = list(reader)
            # Match ranking scores with predictions if possible
            for row in ranking_data:
                model_name = f"seed-{row['seed']}_sample-{row['sample']}"
                for pred in all_predictions:
                    if pred['model'] == model_name:
                        pred['csv_ranking'] = float(row['ranking_score'])

    # Sort by ranking score
    all_predictions.sort(key=lambda x: x.get('ranking_score', 0) or 0, reverse=True)

    # Get chain information from the first available confidence file
    n_chains = None
    chain_lengths = None
    if all_predictions:
        if os.path.exists(main_conf):
            n_chains, chain_lengths = get_chain_info_af3(main_conf)
        elif conf_files:
            n_chains, chain_lengths = get_chain_info_af3(conf_files[0])

    # Calculate statistics
    iptm_values = [p['iptm'] for p in all_predictions if p['iptm'] is not None]
    ptm_values = [p['ptm'] for p in all_predictions if p['ptm'] is not None]
    ranking_values = [p['ranking_score'] for p in all_predictions if p['ranking_score'] is not None]
    plddt_values = [p['avg_plddt'] for p in all_predictions if p['avg_plddt'] is not None]
    pae_values = [p['mean_pae'] for p in all_predictions if p['mean_pae'] is not None]

    def calc_stats(values):
        if not values:
            return None, None, None, None
        return np.mean(values), np.std(values), max(values), min(values)

    iptm_avg, iptm_std, iptm_max, iptm_min = calc_stats(iptm_values)
    ptm_avg, ptm_std, ptm_max, ptm_min = calc_stats(ptm_values)
    ranking_avg, ranking_std, ranking_max, ranking_min = calc_stats(ranking_values)
    plddt_avg, plddt_std, plddt_max, plddt_min = calc_stats(plddt_values)
    pae_avg, pae_std, pae_max, pae_min = calc_stats(pae_values)

    return {
        'name': interaction_name,
        'n_chains': n_chains,
        'chain_lengths': chain_lengths,
        'predictions': all_predictions,
        'stats': {
            'iptm': {'avg': iptm_avg, 'std': iptm_std, 'max': iptm_max, 'min': iptm_min},
            'ptm': {'avg': ptm_avg, 'std': ptm_std, 'max': ptm_max, 'min': ptm_min},
            'ranking': {'avg': ranking_avg, 'std': ranking_std, 'max': ranking_max, 'min': ranking_min},
            'plddt': {'avg': plddt_avg, 'std': plddt_std, 'max': plddt_max, 'min': plddt_min},
            'pae': {'avg': pae_avg, 'std': pae_std, 'max': pae_max, 'min': pae_min}
        }
    }

def generate_markdown_report(interaction_data, output_file):
    """Generate a detailed markdown report for a single interaction."""

    with open(output_file, 'w') as f:
        f.write(f"# AlphaFold3 Multimer Interaction Analysis: {interaction_data['name']}\n\n")

        if interaction_data['n_chains'] and interaction_data['chain_lengths']:
            f.write(f"**Number of chains:** {interaction_data['n_chains']}\n")
            f.write(f"**Chain lengths:** {interaction_data['chain_lengths']} (Total: {sum(interaction_data['chain_lengths'])} residues)\n\n")

        f.write("## Key Metrics Explained\n\n")
        f.write("- **ipTM (Interface pTM):** Interaction confidence score (0-1)\n")
        f.write("  - >0.8: Strong interaction confidence\n")
        f.write("  - 0.6-0.8: Moderate interaction confidence\n")
        f.write("  - 0.4-0.6: Weak interaction confidence\n")
        f.write("  - <0.4: Very weak/no interaction\n")
        f.write("- **pTM:** Overall structural confidence (0-1)\n")
        f.write("- **Ranking Score:** AlphaFold3's confidence metric\n")
        f.write("- **pLDDT:** Per-residue confidence (0-100)\n")
        f.write("- **PAE:** Predicted Aligned Error (lower is better)\n")
        f.write("- **Fraction Disordered:** Proportion of disordered regions\n\n")

        f.write("## Predictions Ranked by Confidence\n\n")
        f.write("| Rank | Model | ipTM | pTM | Ranking | pLDDT (avg) | PAE | Disordered | Category |\n")
        f.write("|------|-------|------|-----|---------|-------------|-----|------------|----------|\n")

        for i, pred in enumerate(interaction_data['predictions'], 1):
            iptm_str = f"{pred['iptm']:.4f}" if pred['iptm'] is not None else "N/A"
            ptm_str = f"{pred['ptm']:.4f}" if pred['ptm'] is not None else "N/A"
            rank_str = f"{pred['ranking_score']:.4f}" if pred['ranking_score'] is not None else "N/A"
            pae_str = f"{pred['mean_pae']:.1f}" if pred['mean_pae'] is not None else "N/A"
            plddt_str = f"{pred['avg_plddt']:.1f}" if pred['avg_plddt'] is not None else "N/A"
            disorder_str = f"{pred['fraction_disordered']:.2f}" if pred['fraction_disordered'] is not None else "N/A"
            category, symbol = categorize_confidence(pred['iptm'])

            f.write(f"| {i} | {pred['model']} | {iptm_str} | {ptm_str} | {rank_str} | ")
            f.write(f"{plddt_str} | {pae_str} | {disorder_str} | {symbol} {category} |\n")

        f.write("\n## Summary\n\n")

        if interaction_data['predictions'] and interaction_data['predictions'][0]['iptm'] is not None:
            best_iptm = interaction_data['predictions'][0]['iptm']
            category, symbol = categorize_confidence(best_iptm)

            f.write(f"**Best ipTM score:** {best_iptm:.4f} - {symbol} {category} interaction confidence\n\n")

            # Calculate variation
            iptm_values = [p['iptm'] for p in interaction_data['predictions'] if p['iptm'] is not None]
            if len(iptm_values) > 1:
                iptm_mean = np.mean(iptm_values)
                iptm_std = np.std(iptm_values)
                iptm_cv = (iptm_std / iptm_mean * 100) if iptm_mean > 0 else 0

                f.write("### Consistency across models:\n")
                f.write(f"- ipTM: {iptm_mean:.4f} ± {iptm_std:.4f} (CV: {iptm_cv:.1f}%)\n")

                if iptm_cv < 10:
                    f.write("- Assessment: Highly consistent predictions ✓\n")
                elif iptm_cv < 20:
                    f.write("- Assessment: Moderately consistent predictions\n")
                else:
                    f.write("- Assessment: Variable predictions (higher uncertainty)\n")

            f.write("\n### Interpretation:\n\n")

            if best_iptm > 0.8:
                f.write("**✓✓✓ STRONG INTERACTION PREDICTED**\n\n")
                f.write("AlphaFold3 predicts with high confidence that these proteins interact. ")
                f.write("The predicted interface is likely reliable.\n")
            elif best_iptm > 0.6:
                f.write("**✓✓ MODERATE INTERACTION PREDICTED**\n\n")
                f.write("AlphaFold3 suggests these proteins may interact, but with some uncertainty. ")
                f.write("Consider additional experimental validation.\n")
            elif best_iptm > 0.4:
                f.write("**✓ WEAK INTERACTION PREDICTED**\n\n")
                f.write("Limited confidence in the interaction. ")
                f.write("The interface prediction is uncertain.\n")
            else:
                f.write("**✗ NO CLEAR INTERACTION PREDICTED**\n\n")
                f.write("The proteins likely don't interact, or AlphaFold3 cannot ")
                f.write("confidently predict their interface with available information.\n")

def get_summary_statistics(all_interactions):
    """Calculate summary statistics for all interactions."""

    # Collect all metrics from best predictions
    all_best_iptm = []
    all_best_ptm = []
    all_best_ranking = []
    all_best_plddt = []
    all_best_pae = []

    # Collect all metrics from all models (for overall stats)
    all_avg_iptm = []
    all_avg_ptm = []
    all_avg_ranking = []
    all_avg_plddt = []
    all_avg_pae = []

    for interaction in all_interactions:
        if interaction and interaction['predictions']:
            # Use best (first) prediction for each interaction
            best_pred = interaction['predictions'][0]
            if best_pred['iptm'] is not None:
                all_best_iptm.append(best_pred['iptm'])
            if best_pred['ptm'] is not None:
                all_best_ptm.append(best_pred['ptm'])
            if best_pred['ranking_score'] is not None:
                all_best_ranking.append(best_pred['ranking_score'])
            if best_pred['avg_plddt'] is not None:
                all_best_plddt.append(best_pred['avg_plddt'])
            if best_pred['mean_pae'] is not None:
                all_best_pae.append(best_pred['mean_pae'])

            # Collect average stats
            stats = interaction['stats']
            if stats['iptm']['avg'] is not None:
                all_avg_iptm.append(stats['iptm']['avg'])
            if stats['ptm']['avg'] is not None:
                all_avg_ptm.append(stats['ptm']['avg'])
            if stats['ranking']['avg'] is not None:
                all_avg_ranking.append(stats['ranking']['avg'])
            if stats['plddt']['avg'] is not None:
                all_avg_plddt.append(stats['plddt']['avg'])
            if stats['pae']['avg'] is not None:
                all_avg_pae.append(stats['pae']['avg'])

    def safe_stats(values):
        if not values:
            return None, None, None, None
        return np.mean(values), np.std(values), max(values), min(values)

    return {
        'best_iptm': safe_stats(all_best_iptm),
        'best_ptm': safe_stats(all_best_ptm),
        'best_ranking': safe_stats(all_best_ranking),
        'best_plddt': safe_stats(all_best_plddt),
        'best_pae': safe_stats(all_best_pae),
        'avg_iptm': safe_stats(all_avg_iptm),
        'avg_ptm': safe_stats(all_avg_ptm),
        'avg_ranking': safe_stats(all_avg_ranking),
        'avg_plddt': safe_stats(all_avg_plddt),
        'avg_pae': safe_stats(all_avg_pae)
    }

def main():
    parser = argparse.ArgumentParser(description='Analyze AlphaFold3 Multimer interactions in batch')
    parser.add_argument('destination', type=str,
                        help='Destination folder containing AlphaFold3 multimer predictions')
    parser.add_argument('--keep-legacy-cols', action='store_true',
                        help='also emit Category, N_Chains, Total_Length (dropped by default)')
    args = parser.parse_args()

    destination = Path(args.destination)

    if not destination.exists():
        print(f"Error: Destination folder '{destination}' does not exist!")
        sys.exit(1)

    # Create output directory
    output_dir = destination / "AF3_Interaction_analyses"
    output_dir.mkdir(exist_ok=True)

    print(f"\nAnalyzing AlphaFold3 predictions in: {destination}")
    print(f"Output will be saved to: {output_dir}\n")

    # Find all subdirectories (looking for multimer_pair_* or pair_* pattern)
    subdirs = sorted([d for d in destination.iterdir()
                     if d.is_dir() and d.name.startswith('multimer_pair_')])

    if not subdirs:
        # Try with just pair_ prefix
        subdirs = sorted([d for d in destination.iterdir()
                         if d.is_dir() and d.name.startswith('pair_')])

    if not subdirs:
        # Try all subdirectories except output folder
        subdirs = [d for d in destination.iterdir()
                  if d.is_dir() and d.name != "AF3_Interaction_analyses"]
        subdirs.sort()

    if not subdirs:
        print("No subdirectories found for analysis!")
        sys.exit(1)

    print(f"Found {len(subdirs)} protein pairs to analyze\n")

    # Analyze each interaction
    all_interactions = []

    for subdir in subdirs:
        print(f"Analyzing {subdir.name}...")
        interaction_data = analyze_single_interaction_af3(str(subdir), subdir.name)

        if interaction_data and interaction_data['predictions']:
            all_interactions.append(interaction_data)

            # Generate individual markdown report
            md_output = output_dir / f"{subdir.name}_analysis.md"
            generate_markdown_report(interaction_data, str(md_output))
            print(f"  ✓ Report saved to {md_output.name}")
        else:
            print(f"  ✗ No results found in {subdir.name}")

    # Generate summary CSV with folder name
    folder_name = destination.name
    csv_output = output_dir / f"AF3_interaction_summary_{folder_name}.csv"

    with open(csv_output, 'w', newline='') as csvfile:
        fieldnames = [
            'Interaction',
            'Best_ipTM', 'Avg_ipTM', 'SD_ipTM', 'High_ipTM', 'Low_ipTM',
            'Best_pTM', 'Avg_pTM', 'SD_pTM', 'High_pTM', 'Low_pTM',
            'Best_Ranking', 'Avg_Ranking', 'SD_Ranking', 'High_Ranking', 'Low_Ranking',
            'Best_pLDDT', 'Avg_pLDDT', 'SD_pLDDT', 'High_pLDDT', 'Low_pLDDT',
            'Best_PAE', 'Avg_PAE', 'SD_PAE', 'High_PAE', 'Low_PAE',
        ]
        if getattr(args, 'keep_legacy_cols', False):
            fieldnames += ['Category', 'N_Chains', 'Total_Length']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()

        for interaction in all_interactions:
            if interaction and interaction['predictions']:
                best_pred = interaction['predictions'][0]
                category, _ = categorize_confidence(best_pred['iptm'])
                total_length = sum(interaction['chain_lengths']) if interaction['chain_lengths'] else None
                stats = interaction['stats']

                writer.writerow({
                    'Interaction': interaction['name'],
                    'Best_ipTM': f"{best_pred['iptm']:.4f}" if best_pred['iptm'] is not None else '',
                    'Avg_ipTM': f"{stats['iptm']['avg']:.4f}" if stats['iptm']['avg'] is not None else '',
                    'SD_ipTM': f"{stats['iptm']['std']:.4f}" if stats['iptm']['std'] is not None else '',
                    'High_ipTM': f"{stats['iptm']['max']:.4f}" if stats['iptm']['max'] is not None else '',
                    'Low_ipTM': f"{stats['iptm']['min']:.4f}" if stats['iptm']['min'] is not None else '',
                    'Best_pTM': f"{best_pred['ptm']:.4f}" if best_pred['ptm'] is not None else '',
                    'Avg_pTM': f"{stats['ptm']['avg']:.4f}" if stats['ptm']['avg'] is not None else '',
                    'SD_pTM': f"{stats['ptm']['std']:.4f}" if stats['ptm']['std'] is not None else '',
                    'High_pTM': f"{stats['ptm']['max']:.4f}" if stats['ptm']['max'] is not None else '',
                    'Low_pTM': f"{stats['ptm']['min']:.4f}" if stats['ptm']['min'] is not None else '',
                    'Best_Ranking': f"{best_pred['ranking_score']:.4f}" if best_pred['ranking_score'] is not None else '',
                    'Avg_Ranking': f"{stats['ranking']['avg']:.4f}" if stats['ranking']['avg'] is not None else '',
                    'SD_Ranking': f"{stats['ranking']['std']:.4f}" if stats['ranking']['std'] is not None else '',
                    'High_Ranking': f"{stats['ranking']['max']:.4f}" if stats['ranking']['max'] is not None else '',
                    'Low_Ranking': f"{stats['ranking']['min']:.4f}" if stats['ranking']['min'] is not None else '',
                    'Best_pLDDT': f"{best_pred['avg_plddt']:.2f}" if best_pred['avg_plddt'] is not None else '',
                    'Avg_pLDDT': f"{stats['plddt']['avg']:.2f}" if stats['plddt']['avg'] is not None else '',
                    'SD_pLDDT': f"{stats['plddt']['std']:.2f}" if stats['plddt']['std'] is not None else '',
                    'High_pLDDT': f"{stats['plddt']['max']:.2f}" if stats['plddt']['max'] is not None else '',
                    'Low_pLDDT': f"{stats['plddt']['min']:.2f}" if stats['plddt']['min'] is not None else '',
                    'Best_PAE': f"{best_pred['mean_pae']:.2f}" if best_pred['mean_pae'] is not None else '',
                    'Avg_PAE': f"{stats['pae']['avg']:.2f}" if stats['pae']['avg'] is not None else '',
                    'SD_PAE': f"{stats['pae']['std']:.2f}" if stats['pae']['std'] is not None else '',
                    'High_PAE': f"{stats['pae']['max']:.2f}" if stats['pae']['max'] is not None else '',
                    'Low_PAE': f"{stats['pae']['min']:.2f}" if stats['pae']['min'] is not None else '',
                    'Category': category,
                    'N_Chains': interaction['n_chains'] if interaction['n_chains'] else '',
                    'Total_Length': total_length if total_length else ''
                })

    # Calculate summary statistics for console output
    stats = get_summary_statistics(all_interactions)

    print(f"\n✓ Summary CSV saved to {csv_output.name}")

    # Print summary to console
    print("\n" + "="*80)
    print("ALPHAFOLD3 ANALYSIS COMPLETE")
    print("="*80)
    print(f"Total interactions analyzed: {len(all_interactions)}")

    if stats['best_iptm'][0] is not None:
        print(f"\nOverall Statistics (Best Models):")
        print(f"  ipTM: avg={stats['best_iptm'][0]:.4f}±{stats['best_iptm'][1]:.4f}, highest={stats['best_iptm'][2]:.4f}, lowest={stats['best_iptm'][3]:.4f}")
        print(f"  pTM: avg={stats['best_ptm'][0]:.4f}±{stats['best_ptm'][1]:.4f}, highest={stats['best_ptm'][2]:.4f}, lowest={stats['best_ptm'][3]:.4f}")
        print(f"  Ranking: avg={stats['best_ranking'][0]:.4f}±{stats['best_ranking'][1]:.4f}, highest={stats['best_ranking'][2]:.4f}, lowest={stats['best_ranking'][3]:.4f}")
        print(f"  pLDDT: avg={stats['best_plddt'][0]:.2f}±{stats['best_plddt'][1]:.2f}, highest={stats['best_plddt'][2]:.2f}, lowest={stats['best_plddt'][3]:.2f}")
        if stats['best_pae'][0] is not None:
            print(f"  PAE: avg={stats['best_pae'][0]:.2f}±{stats['best_pae'][1]:.2f}, lowest={stats['best_pae'][3]:.2f}, highest={stats['best_pae'][2]:.2f}")

    print(f"\nResults saved in: {output_dir}")
    print("  - Individual analysis reports: *_analysis.md")
    print(f"  - Summary CSV: {csv_output.name}")

if __name__ == "__main__":
    main()