"""Scott-Knott ESD + Cliff's δ statistical tests.

Scott-Knott ESD: ranks methods into statistically distinct tiers.
Cliff's δ: non-parametric effect size (alternative to Vargha-Delaney Â₁₂).

Uses per-target 30-rep means as observations (25 data points per method).

Usage:
  python3 experiment_scott_knott.py
"""
import csv
import numpy as np
from collections import defaultdict
from scipy import stats
from itertools import combinations


# ============ Load per-target means ============

def load_per_target(path):
    raw = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in csv.DictReader(open(path)):
        m, t = r['method'], r['target']
        for k in ['auc', 'mcc']:
            if k in r:
                try: raw[m][t][k].append(float(r[k]))
                except: pass
    result = {}
    for m in raw:
        result[m] = {}
        for t in raw[m]:
            result[m][t] = {k: np.mean(raw[m][t][k]) for k in raw[m][t]}
    return result


def get_vector(pt, method, metric, targets):
    return np.array([pt[method][t][metric] for t in targets
                     if t in pt.get(method, {})])


# ============ Cliff's δ ============

def cliffs_delta(x, y):
    """Cliff's δ: effect size. Range [-1, 1].
    |δ| < 0.147 = negligible, < 0.33 = small, < 0.474 = medium, else large.
    """
    n_x, n_y = len(x), len(y)
    count = 0
    for xi in x:
        for yi in y:
            if xi > yi:
                count += 1
            elif xi < yi:
                count -= 1
    return count / (n_x * n_y)


def cliffs_delta_label(d):
    ad = abs(d)
    if ad < 0.147: return "negligible"
    elif ad < 0.33: return "small"
    elif ad < 0.474: return "medium"
    else: return "large"


# ============ Scott-Knott ESD ============

def scott_knott_esd(data_dict, alpha=0.05):
    """Scott-Knott Effect Size Difference test.

    Recursively partitions methods into groups where adjacent methods
    have statistically significant AND meaningfully different performance.

    Args:
        data_dict: {method_name: np.array of observations}
        alpha: significance level

    Returns:
        list of groups, each group is a list of (method, mean) sorted by mean descending
    """
    methods = sorted(data_dict.keys(), key=lambda m: -np.mean(data_dict[m]))
    if len(methods) <= 1:
        return [[(m, np.mean(data_dict[m])) for m in methods]]

    # Find best split point
    all_means = [np.mean(data_dict[m]) for m in methods]
    best_split = None
    best_reduction = -1

    grand_mean = np.mean(all_means)
    total_ss = sum((v - grand_mean) ** 2 for v in all_means)

    for i in range(1, len(methods)):
        left = all_means[:i]
        right = all_means[i:]
        left_mean = np.mean(left)
        right_mean = np.mean(right)
        between_ss = len(left) * (left_mean - grand_mean) ** 2 + \
                     len(right) * (right_mean - grand_mean) ** 2
        if between_ss > best_reduction:
            best_reduction = between_ss
            best_split = i

    if best_split is None or best_split == 0 or best_split == len(methods):
        return [[(m, np.mean(data_dict[m])) for m in methods]]

    left_methods = methods[:best_split]
    right_methods = methods[best_split:]

    # Check statistical significance (Kruskal-Wallis on left vs right)
    left_data = np.concatenate([data_dict[m] for m in left_methods])
    right_data = np.concatenate([data_dict[m] for m in right_methods])

    try:
        _, p_value = stats.mannwhitneyu(left_data, right_data, alternative='two-sided')
    except:
        p_value = 1.0

    # Check effect size (Cliff's δ between group means)
    left_means = np.array([np.mean(data_dict[m]) for m in left_methods])
    right_means = np.array([np.mean(data_dict[m]) for m in right_methods])
    delta = cliffs_delta(left_means, right_means)

    # If not significant or negligible effect, don't split
    if p_value >= alpha or abs(delta) < 0.147:
        return [[(m, np.mean(data_dict[m])) for m in methods]]

    # Recursively split
    left_dict = {m: data_dict[m] for m in left_methods}
    right_dict = {m: data_dict[m] for m in right_methods}
    return scott_knott_esd(left_dict, alpha) + scott_knott_esd(right_dict, alpha)


# ============ Main ============

def main():
    # Load all data
    moe = load_per_target('results/moe_30rep_results.csv')
    base = load_per_target('results/pytorch_final_results.csv')
    pub = load_per_target('results/baselines_published_30rep_results.csv')

    all_pt = {}
    all_pt.update(moe)
    all_pt.update(base)
    all_pt.update(pub)

    targets = sorted(set.intersection(*[set(all_pt[m].keys()) for m in all_pt if all_pt[m]]))
    print(f"Targets: {len(targets)}")

    # Methods to compare
    dimoe = 'MoE_V3_ExpertDICS'
    all_methods = [dimoe, 'AllSourceMMD', 'AllSourceNN', 'ASCSA',
                   'DDSelect_DANN', 'DDSelect_MMD',
                   'MASTER', 'BurakFilter', 'DSSDPP', 'ThreeSW_MSTL']
    all_methods = [m for m in all_methods if m in all_pt]

    for metric in ['auc', 'mcc']:
        print(f"\n{'='*70}")
        print(f"METRIC: {metric.upper()}")
        print(f"{'='*70}")

        # Build data dict
        data_dict = {}
        for m in all_methods:
            vec = get_vector(all_pt, m, metric, targets)
            if len(vec) == len(targets):
                data_dict[m] = vec

        # ---- Scott-Knott ESD ----
        print(f"\n--- Scott-Knott ESD Ranking ({metric.upper()}) ---")
        groups = scott_knott_esd(data_dict)
        for tier, group in enumerate(groups, 1):
            methods_in_tier = [(m, v) for m, v in group]
            methods_str = ", ".join([f"{m}({v:.4f})" for m, v in methods_in_tier])
            print(f"  Tier {tier}: {methods_str}")

        # ---- Cliff's δ (DiMoE vs each) ----
        print(f"\n--- Cliff's δ (DiMoE vs each baseline, {metric.upper()}) ---")
        print(f"{'Comparison':<35} {'δ':>8} {'|δ|':>8} {'Effect':>12}")
        print("-" * 65)

        dimoe_vec = data_dict.get(dimoe)
        if dimoe_vec is None:
            print("  DiMoE not found!")
            continue

        for bm in all_methods:
            if bm == dimoe:
                continue
            bm_vec = data_dict.get(bm)
            if bm_vec is None:
                continue
            d = cliffs_delta(dimoe_vec, bm_vec)
            label = cliffs_delta_label(d)
            print(f"  DiMoE vs {bm:<25} {d:>+8.3f} {abs(d):>8.3f} {label:>12}")

    # ---- Paper table format ----
    print(f"\n{'='*70}")
    print("PAPER TABLE: Scott-Knott ESD Tiers + Cliff's δ")
    print(f"{'='*70}")

    for metric in ['auc', 'mcc']:
        data_dict = {}
        for m in all_methods:
            vec = get_vector(all_pt, m, metric, targets)
            if len(vec) == len(targets):
                data_dict[m] = vec

        groups = scott_knott_esd(data_dict)
        print(f"\n{metric.upper()} Scott-Knott ESD Tiers:")
        print(f"| Tier | Methods | Mean {metric.upper()} |")
        print(f"|:---:|---|:---:|")
        for tier, group in enumerate(groups, 1):
            for m, v in group:
                print(f"| {tier} | {m} | {v:.4f} |")

        print(f"\nCliff's δ (DiMoE vs baselines, {metric.upper()}):")
        print(f"| Comparison | δ | Effect |")
        print(f"|---|:---:|:---:|")
        dimoe_vec = data_dict.get(dimoe)
        if dimoe_vec is not None:
            for bm in all_methods:
                if bm == dimoe: continue
                bm_vec = data_dict.get(bm)
                if bm_vec is None: continue
                d = cliffs_delta(dimoe_vec, bm_vec)
                print(f"| DiMoE vs {bm} | {d:+.3f} | {cliffs_delta_label(d)} |")


if __name__ == "__main__":
    main()
