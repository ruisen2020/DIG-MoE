"""Statistical tests for DiMoE paper.

Computes:
1. Friedman test (multi-method overall comparison)
2. Wilcoxon signed-rank test with BH correction (pairwise)
3. Vargha-Delaney Â₁₂ effect size

Uses per-target means from 30-rep data (not per-rep — following ASCSA protocol).
Each target project = one observation, 25 observations total.

Usage:
  python3 experiment_statistical_tests.py
"""
import csv
import os
from collections import defaultdict
import numpy as np
from scipy import stats

# ============ Load data ============

def load_per_target_means(csv_path):
    """Load CSV, compute per-target mean for each method."""
    rows = list(csv.DictReader(open(csv_path)))
    # group by (method, target) → list of values
    raw = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        m = r['method']; t = r['target']
        for k in ['auc', 'mcc', 'f1']:
            if k in r:
                raw[m][t][k].append(float(r[k]))
    # per-target mean
    result = {}
    for m in raw:
        result[m] = {}
        for t in raw[m]:
            result[m][t] = {k: np.mean(raw[m][t][k]) for k in raw[m][t]}
    return result


def get_target_vector(pt, method, metric, targets):
    """Get ordered vector of per-target means for one method+metric."""
    return np.array([pt[method][t][metric] for t in targets if t in pt[method]])


# ============ Statistical tests ============

def vargha_delaney(x, y):
    """Vargha-Delaney Â₁₂: probability that x > y."""
    nx, ny = len(x), len(y)
    r = stats.rankdata(np.concatenate([x, y]))
    r1 = r[:nx].sum()
    a12 = (r1 / nx - (nx + 1) / 2) / ny
    return a12


def effect_size_label(a12):
    """Interpret Â₁₂ following standard thresholds."""
    d = abs(a12 - 0.5)
    if d < 0.06: return "negligible"
    elif d < 0.14: return "small"
    elif d < 0.21: return "medium"
    else: return "large"


def benjamini_hochberg(p_values):
    """BH correction for multiple comparisons."""
    n = len(p_values)
    sorted_idx = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_idx]
    adjusted = np.zeros(n)
    for i in range(n - 1, -1, -1):
        if i == n - 1:
            adjusted[sorted_idx[i]] = sorted_p[i]
        else:
            adjusted[sorted_idx[i]] = min(
                sorted_p[i] * n / (i + 1),
                adjusted[sorted_idx[i + 1]]
            )
    return np.clip(adjusted, 0, 1)


# ============ Main ============

def main():
    # Load all data sources
    moe_pt = load_per_target_means('results/moe_30rep_results.csv')
    base_pt = load_per_target_means('results/pytorch_final_results.csv')
    pub_pt = load_per_target_means('results/baselines_published_30rep_results.csv')

    # Merge all into one dict
    all_pt = {}
    all_pt.update(moe_pt)
    all_pt.update(base_pt)
    all_pt.update(pub_pt)

    # Target order
    targets = sorted(set.intersection(*[set(all_pt[m].keys()) for m in all_pt if all_pt[m]]))
    print(f"Targets: {len(targets)}")
    print(f"Methods: {sorted(all_pt.keys())}")

    # Define comparison groups
    dimoe = 'MoE_V3_ExpertDICS'
    baselines = ['AllSourceMMD', 'AllSourceNN', 'ASCSA', 'DDSelect_DANN', 'DDSelect_MMD',
                 'MASTER', 'BurakFilter', 'DSSDPP', 'ThreeSW_MSTL']
    # Filter to methods that have all targets
    baselines = [m for m in baselines if m in all_pt and
                 all(t in all_pt[m] for t in targets)]

    print(f"\nDiMoE method: {dimoe}")
    print(f"Baselines: {baselines}")

    for metric in ['auc', 'mcc']:
        print(f"\n{'='*70}")
        print(f"METRIC: {metric.upper()}")
        print(f"{'='*70}")

        # Get DiMoE vector
        dimoe_vec = get_target_vector(all_pt, dimoe, metric, targets)

        # ---- Friedman test ----
        all_methods = [dimoe] + baselines
        method_vectors = [get_target_vector(all_pt, m, metric, targets) for m in all_methods]
        # Only include methods with same length
        valid = [(m, v) for m, v in zip(all_methods, method_vectors) if len(v) == len(targets)]
        if len(valid) >= 3:
            friedman_stat, friedman_p = stats.friedmanchisquare(*[v for _, v in valid])
            print(f"\n--- Friedman Test ({len(valid)} methods, {len(targets)} targets) ---")
            print(f"  χ² = {friedman_stat:.4f}")
            print(f"  p  = {friedman_p:.2e}")
            if friedman_p < 0.05:
                print(f"  → Significant (p < 0.05): methods differ overall ✓")
            else:
                print(f"  → Not significant (p ≥ 0.05)")

        # ---- Pairwise Wilcoxon + BH correction ----
        print(f"\n--- Wilcoxon Signed-Rank Tests (DiMoE vs each baseline) ---")
        print(f"{'Comparison':<35} {'Â₁₂':>6} {'Effect':>10} {'p-raw':>12} {'p-BH':>12} {'Sig':>5}")
        print("-" * 85)

        raw_p_values = []
        comparisons = []
        for bm in baselines:
            bm_vec = get_target_vector(all_pt, bm, metric, targets)
            if len(bm_vec) != len(dimoe_vec):
                continue
            try:
                stat, p = stats.wilcoxon(dimoe_vec, bm_vec, alternative='two-sided')
            except Exception:
                p = 1.0
            a12 = vargha_delaney(dimoe_vec, bm_vec)
            raw_p_values.append(p)
            comparisons.append((bm, a12, p))

        # BH correction
        if raw_p_values:
            adjusted_p = benjamini_hochberg(raw_p_values)
            for i, (bm, a12, p_raw) in enumerate(comparisons):
                p_bh = adjusted_p[i]
                eff = effect_size_label(a12)
                sig = "✓" if p_bh < 0.05 else "✗"
                print(f"DiMoE vs {bm:<25} {a12:>6.3f} {eff:>10} {p_raw:>12.2e} {p_bh:>12.2e} {sig:>5}")

        # ---- Win/Tie/Lose ----
        print(f"\n--- Win/Tie/Lose ({metric.upper()}, threshold ±0.005) ---")
        for bm in baselines:
            bm_vec = get_target_vector(all_pt, bm, metric, targets)
            if len(bm_vec) != len(dimoe_vec): continue
            w = sum(1 for a, b in zip(dimoe_vec, bm_vec) if a - b > 0.005)
            t = sum(1 for a, b in zip(dimoe_vec, bm_vec) if abs(a - b) <= 0.005)
            l = sum(1 for a, b in zip(dimoe_vec, bm_vec) if b - a > 0.005)
            print(f"  DiMoE vs {bm:<25} {w}/{t}/{l}")

    # ---- Summary table for paper ----
    print(f"\n{'='*70}")
    print("PAPER TABLE: Statistical Comparison (for copy-paste into LaTeX/MD)")
    print(f"{'='*70}")
    print()
    print("| Test / Comparison | AUC | MCC |")
    print("|---|---|---|")

    # Friedman
    for metric in ['auc', 'mcc']:
        all_methods = [dimoe] + baselines
        method_vectors = [get_target_vector(all_pt, m, metric, targets) for m in all_methods]
        valid = [(m, v) for m, v in zip(all_methods, method_vectors) if len(v) == len(targets)]
        if len(valid) >= 3:
            _, p = stats.friedmanchisquare(*[v for _, v in valid])
            if metric == 'auc':
                auc_friedman = p
            else:
                mcc_friedman = p
    print(f"| Friedman (all methods) | p < {auc_friedman:.2e} | p < {mcc_friedman:.2e} |")
    print(f"| | | |")
    print(f"| **Wilcoxon (BH-corrected)** | **Â₁₂ (p-value)** | **Â₁₂ (p-value)** |")

    for bm in baselines:
        auc_line = ""
        mcc_line = ""
        for metric in ['auc', 'mcc']:
            d_vec = get_target_vector(all_pt, dimoe, metric, targets)
            b_vec = get_target_vector(all_pt, bm, metric, targets)
            if len(b_vec) != len(d_vec):
                if metric == 'auc': auc_line = "N/A"
                else: mcc_line = "N/A"
                continue
            try:
                _, p = stats.wilcoxon(d_vec, b_vec)
            except:
                p = 1.0
            a12 = vargha_delaney(d_vec, b_vec)
            eff = effect_size_label(a12)
            cell = f"{a12:.2f} ({p:.2e}) {eff}"
            if metric == 'auc': auc_line = cell
            else: mcc_line = cell
        print(f"| DiMoE vs {bm} | {auc_line} | {mcc_line} |")


if __name__ == "__main__":
    main()
