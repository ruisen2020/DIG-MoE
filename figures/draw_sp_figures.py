#!/usr/bin/env python3
"""Draw all DIG-MoE paper figures.

  Fig.1: DIG-MoE Architecture (Indep-MoE vs new SP)
  Fig.2: Ablation bar chart (component contribution)
  Fig.3: Sensitivity curve (ε)
  Fig.4: Weight function comparison
  Fig.5: Freeze point analysis
  Fig.6: Gradient conflict (Pooled vs SP)
  Fig.7: Noise injection robustness
  Fig.8: NTR comparison

Usage:
  python3 figures/draw_sp_figures.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import csv, json
from pathlib import Path
from collections import defaultdict

OUT = Path(__file__).parent
DATA = Path(__file__).parent.parent / 'results'

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8.5,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.4,
    'lines.linewidth': 1.8,
    'lines.markersize': 7,
})

C_BLUE = '#2166AC'
C_RED = '#D6604D'
C_GREEN = '#27956F'
C_PURPLE = '#8073AC'
C_ORANGE = '#E8BE5D'
C_PINK = '#C57B9B'
C_TEAL = '#4DBEEE'


# ============================================================
# Fig.1: DIG-MoE Architecture
# ============================================================
def draw_architecture():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Indep-MoE (independent experts)
    ax = axes[0]
    ax.set_xlim(0, 10); ax.set_ylim(0, 8)
    ax.set_title('(a) Indep-MoE: Independent Experts', fontsize=12, fontweight='bold')
    ax.axis('off')

    colors = ['#7884B4', '#C57B9B', '#27956F']
    for i in range(3):
        rect = FancyBboxPatch((0.3 + i*3.2, 6.2), 2.5, 1, boxstyle="round,pad=0.1",
                               facecolor=colors[i], edgecolor='black', alpha=0.7)
        ax.add_patch(rect)
        ax.text(1.55 + i*3.2, 6.7, f'Source {i+1}', ha='center', va='center',
                fontsize=9, color='white', fontweight='bold')

        rect = FancyBboxPatch((0.3 + i*3.2, 4.2), 2.5, 1.5, boxstyle="round,pad=0.1",
                               facecolor=C_ORANGE, edgecolor='black', alpha=0.8)
        ax.add_patch(rect)
        ax.text(1.55 + i*3.2, 4.95, f'Expert {i+1}\n(independent)', ha='center',
                va='center', fontsize=8, fontweight='bold')

        ax.annotate('', xy=(1.55 + i*3.2, 5.7), xytext=(1.55 + i*3.2, 6.1),
                    arrowprops=dict(arrowstyle='->', lw=1.5))

    ax.text(5, 3.3, 'DIS Weights: w1, w2, w3', ha='center', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='#E9E2F4', edgecolor='#8068B0'),
            fontweight='bold')

    rect = FancyBboxPatch((2.5, 1.5), 5, 1, boxstyle="round,pad=0.1",
                           facecolor=C_GREEN, edgecolor='black', alpha=0.8)
    ax.add_patch(rect)
    ax.text(5, 2.0, r'$\hat{y} = \Sigma\, w_i \cdot Expert_i(x)$', ha='center', va='center',
            fontsize=11, color='white', fontweight='bold')

    ax.text(5, 0.6, 'X  No shared representation\nX  Redundant low-level features',
            ha='center', fontsize=9, color=C_RED,
            bbox=dict(boxstyle='round', facecolor='#FFE0E0', edgecolor=C_RED))

    # Right: New DIG-MoE
    ax = axes[1]
    ax.set_xlim(0, 10); ax.set_ylim(0, 8)
    ax.set_title('(b) DIG-MoE: Shared Encoder + Private Heads', fontsize=12, fontweight='bold')
    ax.axis('off')

    for i in range(3):
        rect = FancyBboxPatch((0.3 + i*3.2, 6.8), 2.5, 0.7, boxstyle="round,pad=0.1",
                               facecolor=colors[i], edgecolor='black', alpha=0.7)
        ax.add_patch(rect)
        ax.text(1.55 + i*3.2, 7.15, f'Source {i+1}', ha='center', va='center',
                fontsize=9, color='white', fontweight='bold')

    # Shared encoder
    rect = FancyBboxPatch((0.8, 4.8), 8.4, 1.4, boxstyle="round,pad=0.1",
                           facecolor='#4A90D9', edgecolor='black', alpha=0.85)
    ax.add_patch(rect)
    ax.text(5, 5.5, 'Shared Encoder (128→128)', ha='center', va='center',
            fontsize=11, color='white', fontweight='bold')
    ax.text(8.5, 4.95, 'freeze@5', fontsize=8, color='white', style='italic')

    for i in range(3):
        ax.annotate('', xy=(1.55 + i*3.2, 6.2), xytext=(1.55 + i*3.2, 6.7),
                    arrowprops=dict(arrowstyle='->', lw=1.5))

    # Private heads
    head_colors = ['#D4A76A', '#D4A76A', '#D4A76A']
    for i in range(3):
        rect = FancyBboxPatch((0.5 + i*3.2, 3.2), 2.2, 1, boxstyle="round,pad=0.1",
                               facecolor=C_ORANGE, edgecolor='black', alpha=0.8)
        ax.add_patch(rect)
        ax.text(1.6 + i*3.2, 3.7, f'Head {i+1}\n(64→1)', ha='center',
                va='center', fontsize=8, fontweight='bold')
        ax.annotate('', xy=(1.6 + i*3.2, 4.2), xytext=(1.6 + i*3.2, 4.7),
                    arrowprops=dict(arrowstyle='->', lw=1.2, color='gray'))

    ax.text(5, 2.5, 'DIS Weights: w1, w2, w3', ha='center', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='#E9E2F4', edgecolor='#8068B0'),
            fontweight='bold')

    rect = FancyBboxPatch((2.5, 0.8), 5, 1, boxstyle="round,pad=0.1",
                           facecolor=C_GREEN, edgecolor='black', alpha=0.8)
    ax.add_patch(rect)
    ax.text(5, 1.3, r'$\hat{y} = \Sigma\, w_i \cdot \sigma(Head_i(Shared(x)))$', ha='center', va='center',
            fontsize=10, color='white', fontweight='bold')

    ax.text(5, 0.15, 'V  Cross-domain shared features   V  Source-specific heads',
            ha='center', fontsize=9, color=C_GREEN,
            bbox=dict(boxstyle='round', facecolor='#DDF0E8', edgecolor=C_GREEN))

    plt.tight_layout()
    fig.savefig(OUT / 'sp_architecture.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUT / 'sp_architecture.pdf', bbox_inches='tight')
    print(f'Saved: {OUT}/sp_architecture.png/pdf')
    plt.close()


# ============================================================
# Fig.2: Ablation — 4-panel comprehensive
# ============================================================
def _load_ablation_data():
    from scipy.stats import wilcoxon

    GROUPS = {
        "ReLink": ["apache", "safe", "zxing"],
        "AEEEM": ["equinox", "jdt", "lucene", "mylyn", "pde"],
        "JIRA": ["activemq-5.2.0", "derby-10.2.1.6", "groovy-1_5_7",
                 "hbase-0.94.0", "hive-0.9.0", "jruby-1.1", "wicket-1.3.0.a-1"],
        "PROMISE": ["ant-1.3", "ivy-2.0", "jedit-4.1", "log4j-1.0",
                    "synapse-1.2", "tomcat", "xalan-2.4"],
        "Kamei": ["bugzilla", "columba", "postgres"],
    }
    target_to_family = {}
    for fam, ns in GROUPS.items():
        for n in ns:
            target_to_family[n] = fam

    ab_rows = []
    with open(DATA / 'sp_ablation_results.csv') as f:
        ab_rows = list(csv.DictReader(f))

    v3_rows = []
    with open(DATA / 'moe_30rep_results.csv') as f:
        v3_rows = [r for r in csv.DictReader(f) if r['method'] == 'MoE_V3_ExpertDICS']

    by_target = defaultdict(lambda: defaultdict(list))
    for r in ab_rows:
        by_target[r['target']][r['method']].append(
            (float(r['auc']), float(r['mcc'])))
    for r in v3_rows:
        by_target[r['target']]['Indep-MoE'].append(
            (float(r['auc']), float(r['mcc'])))

    targets = sorted(by_target.keys())
    configs = ['SP_full', 'SP_no_gate', 'SP_no_private', 'SP_no_freeze', 'Indep-MoE']

    means = {}
    for cfg in configs:
        auc_list = [np.mean([v[0] for v in by_target[t][cfg]]) for t in targets]
        mcc_list = [np.mean([v[1] for v in by_target[t][cfg]]) for t in targets]
        means[cfg] = {'aucs': np.array(auc_list), 'mccs': np.array(mcc_list),
                      'auc': np.mean(auc_list), 'mcc': np.mean(mcc_list)}

    return targets, configs, means, target_to_family, GROUPS


def draw_ablation():
    from scipy.stats import wilcoxon

    targets, configs, means, target_to_family, GROUPS = _load_ablation_data()
    n_proj = len(targets)
    full_aucs = means['SP_full']['aucs']
    full_mccs = means['SP_full']['mccs']
    full_auc = means['SP_full']['auc']
    full_mcc = means['SP_full']['mcc']

    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.28)

    # ── Panel (a): AUC bar chart ──
    ax1 = fig.add_subplot(gs[0, 0])
    bar_cfgs = [
        ('SP_full\n(A+B+C+D)', 'SP_full', C_BLUE),
        ('-Gate\n(A+B+D)', 'SP_no_gate', C_PURPLE),
        ('-Private\n(A+C+D)', 'SP_no_private', C_ORANGE),
        ('-Freeze\n(A+B+C)', 'SP_no_freeze', C_GREEN),
        ('Indep-MoE\n(-Shared)', 'Indep-MoE', C_RED),
    ]

    x = np.arange(len(bar_cfgs))
    bar_aucs = [means[k]['auc'] for _, k, _ in bar_cfgs]
    bar_colors = [c for _, _, c in bar_cfgs]

    bars = ax1.bar(x, bar_aucs, width=0.6, color=bar_colors,
                   edgecolor='black', linewidth=0.6, alpha=0.85)

    ax1.axhline(y=full_auc, color=C_BLUE, linestyle=':', alpha=0.35, linewidth=1)

    ax1.text(0, bar_aucs[0] + 0.0005, f'{bar_aucs[0]:.4f}', ha='center',
             va='bottom', fontsize=8, fontweight='bold', color=C_BLUE)
    for i in range(1, len(bar_cfgs)):
        aucs_i = means[bar_cfgs[i][1]]['aucs']
        try:
            _, p = wilcoxon(full_aucs, aucs_i)
        except:
            p = 1.0
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        delta = bar_aucs[i] - bar_aucs[0]
        ax1.text(i, bar_aucs[i] + 0.0005, f'{delta:+.4f}\n({sig})',
                 ha='center', va='bottom', fontsize=7, fontweight='bold',
                 color=bar_colors[i])

    ax1.set_xticks(x)
    ax1.set_xticklabels([l for l, _, _ in bar_cfgs], fontsize=7.5)
    ax1.set_ylabel('AUC')
    ax1.set_title('(a) Leave-One-Out Ablation: AUC Comparison', fontweight='bold')
    ax1.set_ylim(0.755, 0.795)
    ax1.grid(True, alpha=0.2, axis='y')

    # ── Panel (b): Marginal contribution (AUC% + MCC%) ──
    ax2 = fig.add_subplot(gs[0, 1])

    comp_labels = ['-Shared', '-Freeze', '-Private', '-Gate']
    comp_keys = ['Indep-MoE', 'SP_no_freeze', 'SP_no_private', 'SP_no_gate']
    comp_colors = [C_BLUE, C_GREEN, C_ORANGE, C_PURPLE]

    marginal_auc = [(full_auc - means[k]['auc']) * 100 for k in comp_keys]
    marginal_mcc = [(full_mcc - means[k]['mcc']) * 100 for k in comp_keys]

    bw = 0.3
    x_comp = np.arange(len(comp_labels))
    ax2.bar(x_comp - bw / 2, marginal_auc, width=bw, color=comp_colors,
            edgecolor='black', linewidth=0.6, alpha=0.85, label='AUC drop (%)')
    ax2.bar(x_comp + bw / 2, marginal_mcc, width=bw, color=comp_colors,
            edgecolor='black', linewidth=0.6, alpha=0.45, hatch='///',
            label='MCC drop (%)')

    sigs = []
    for i in range(len(comp_labels)):
        aucs_i = means[comp_keys[i]]['aucs']
        try:
            _, p = wilcoxon(full_aucs, aucs_i)
        except:
            p = 1.0
        sigs.append('***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns')

    for i in range(len(comp_labels)):
        for vals, offset in [(marginal_auc, -bw / 2), (marginal_mcc, bw / 2)]:
            v = vals[i]
            y = v + 0.04 if v >= 0 else v - 0.1
            ax2.text(x_comp[i] + offset, y, f'{v:+.2f}%', ha='center',
                     va='bottom' if v >= 0 else 'top', fontsize=7,
                     fontweight='bold', color=comp_colors[i])

        top = max(marginal_auc[i], marginal_mcc[i])
        ax2.text(x_comp[i], top + 0.12, sigs[i], ha='center', fontsize=9,
                 fontweight='bold', color=comp_colors[i])

    ax2.axhline(y=0, color='gray', linewidth=0.8, alpha=0.5)
    ax2.set_xticks(x_comp)
    ax2.set_xticklabels(comp_labels, fontsize=9)
    ax2.set_ylabel('Performance Drop (%)')
    ax2.set_title('(b) Component Marginal Contribution', fontweight='bold')
    top_val = max(max(marginal_auc), max(marginal_mcc))
    ax2.set_ylim(-0.3, top_val * 1.3)
    ax2.grid(True, alpha=0.2, axis='y')

    handles = [
        mpatches.Patch(facecolor='gray', alpha=0.85, edgecolor='black',
                       linewidth=0.6, label='AUC drop (%)'),
        mpatches.Patch(facecolor='gray', alpha=0.45, edgecolor='black',
                       linewidth=0.6, hatch='///', label='MCC drop (%)'),
    ]
    ax2.legend(handles=handles, loc='upper right', fontsize=7.5,
               framealpha=0.95, edgecolor='#CCCCCC')

    # ── Panel (c): Per-project heatmap ──
    ax3 = fig.add_subplot(gs[1, 0])

    loo_keys = ['Indep-MoE', 'SP_no_freeze', 'SP_no_private', 'SP_no_gate']
    loo_labels = ['-Shared', '-Freeze', '-Private', '-Gate']
    delta_matrix = np.zeros((n_proj, 4))
    for j, key in enumerate(loo_keys):
        for i, t in enumerate(targets):
            delta_matrix[i, j] = (means[key]['aucs'][i] - full_aucs[i]) * 100

    short_targets = [t[:13] if len(t) > 13 else t for t in targets]

    vmax = max(abs(delta_matrix.min()), abs(delta_matrix.max()))
    vmax = min(vmax, 12)
    im = ax3.imshow(delta_matrix, cmap='RdBu_r', aspect='auto', vmin=-vmax, vmax=vmax)

    ax3.set_xticks(range(4))
    ax3.set_xticklabels(loo_labels, fontsize=9)
    ax3.set_yticks(range(n_proj))
    ax3.set_yticklabels(short_targets, fontsize=6.5)
    ax3.set_title('(c) Per-Project AUC Change (%) vs SP_full', fontweight='bold')

    for i in range(n_proj):
        for j in range(4):
            val = delta_matrix[i, j]
            color = 'white' if abs(val) > vmax * 0.55 else 'black'
            ax3.text(j, i, f'{val:.1f}', ha='center', va='center',
                     fontsize=5, color=color, fontweight='bold')

    cbar = plt.colorbar(im, ax=ax3, shrink=0.85, pad=0.02)
    cbar.set_label('ΔAUC (%)', fontsize=9)
    cbar.ax.tick_params(labelsize=7)

    # ── Panel (d): Per-family contribution breakdown ──
    ax4 = fig.add_subplot(gs[1, 1])

    families = ['ReLink', 'AEEEM', 'JIRA', 'PROMISE', 'Kamei']
    fam_colors_map = {'ReLink': '#7884B4', 'AEEEM': '#C57B9B',
                      'JIRA': '#27956F', 'PROMISE': '#E8BE5D', 'Kamei': '#D98873'}

    comp_short = ['-Shared', '-Freeze', '-Private', '-Gate']
    x4 = np.arange(len(comp_short))
    bw4 = 0.15
    offsets = np.linspace(-(len(families) - 1) * bw4 / 2,
                          (len(families) - 1) * bw4 / 2, len(families))

    for fi, fam in enumerate(families):
        fam_targets = [t for t in targets if target_to_family.get(t) == fam]
        fam_idx = [targets.index(t) for t in fam_targets]
        fam_deltas = []
        for k in comp_keys:
            delta = np.mean(full_aucs[fam_idx] - means[k]['aucs'][fam_idx]) * 100
            fam_deltas.append(delta)
        ax4.bar(x4 + offsets[fi], fam_deltas, width=bw4,
                color=fam_colors_map[fam], edgecolor='black', linewidth=0.4,
                alpha=0.8, label=fam)

    ax4.axhline(y=0, color='gray', linewidth=0.8, alpha=0.5)
    ax4.set_xticks(x4)
    ax4.set_xticklabels(comp_short, fontsize=10)
    ax4.set_ylabel('ΔAUC (%)')
    ax4.set_title('(d) Contribution by Dataset Family', fontweight='bold')
    ax4.grid(True, alpha=0.2, axis='y')
    ax4.legend(fontsize=7, loc='upper right', ncol=2,
               framealpha=0.95, edgecolor='#CCCCCC')

    plt.savefig(OUT / 'sp_ablation.png', dpi=300, bbox_inches='tight')
    plt.savefig(OUT / 'sp_ablation.pdf', bbox_inches='tight')
    print(f'Saved: {OUT}/sp_ablation.png/pdf')
    plt.close()


# ============================================================
# Fig.3: ε Sensitivity
# ============================================================
def draw_sensitivity():
    eps = [0.0, 0.02, 0.05, 0.10, 0.20, 1.0]
    eps_auc = [0.7830, 0.7839, 0.7850, 0.7843, 0.7831, 0.7826]
    eps_mcc = [0.3400, 0.3395, 0.3405, 0.3380, 0.3346, 0.3340]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    ax1.plot(eps, eps_auc, 'o-', color=C_BLUE, linewidth=2, markersize=8, label='AUC', zorder=3)
    ax1.set_xlabel('ε (weight floor)', fontsize=12)
    ax1.set_ylabel('AUC', fontsize=12, color=C_BLUE)
    ax1.tick_params(axis='y', labelcolor=C_BLUE)
    ax1.set_ylim(0.780, 0.788)

    ax2 = ax1.twinx()
    ax2.plot(eps, eps_mcc, 's--', color=C_PINK, linewidth=2, markersize=8, label='MCC', zorder=3)
    ax2.set_ylabel('MCC', fontsize=12, color=C_PINK)
    ax2.tick_params(axis='y', labelcolor=C_PINK)

    ax1.axvspan(0, 0.10, alpha=0.08, color='green')
    ax1.axvline(x=0.05, color=C_GREEN, linestyle=':', alpha=0.7)
    ax1.annotate('ε=0.05 (default)\nAUC=0.7850', xy=(0.05, 0.7850),
                xytext=(0.45, 0.7865), fontsize=9,
                arrowprops=dict(arrowstyle='->', color='gray'),
                bbox=dict(boxstyle='round', facecolor='lightyellow'))

    ax1.set_title('ε Sensitivity Analysis (DIG-MoE)', fontsize=12, fontweight='bold')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1+lines2, labels1+labels2, loc='lower left')
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT / 'sp_sensitivity.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUT / 'sp_sensitivity.pdf', bbox_inches='tight')
    print(f'Saved: {OUT}/sp_sensitivity.png/pdf')
    plt.close()


# ============================================================
# Fig.4: Weight function comparison
# ============================================================
def draw_weight_functions():
    wfs = ['DIS', 'KS', 'Chi2', 'MMD', 'KL', 'Uniform', 'Frobenius']
    aucs = [0.7841, 0.7837, 0.7837, 0.7836, 0.7833, 0.7825, 0.7819]
    mccs = [0.3371, 0.3345, 0.3342, 0.3359, 0.3352, 0.3316, 0.3302]
    f1s  = [0.4578, 0.4499, 0.4458, 0.4505, 0.4482, 0.4445, 0.4433]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left: AUC comparison (zoomed in)
    x = np.arange(len(wfs))
    colors = [C_BLUE] + ['#5B9BD5'] * 6
    bars = ax1.bar(x, aucs, color=colors, edgecolor='black', linewidth=0.5, width=0.6)
    bars[0].set_edgecolor(C_BLUE)
    bars[0].set_linewidth(2)

    ax1.set_xticks(x)
    ax1.set_xticklabels(wfs, fontsize=10)
    ax1.set_ylabel('AUC', fontsize=12)
    ax1.set_title('(a) AUC by Weight Function', fontsize=12, fontweight='bold')
    ax1.set_ylim(0.780, 0.786)
    ax1.axhline(y=0.7841, color=C_BLUE, linestyle=':', alpha=0.3)
    ax1.grid(axis='y', alpha=0.3)

    for i, v in enumerate(aucs):
        ax1.text(i, v + 0.0002, f'{v:.4f}', ha='center', va='bottom', fontsize=8.5,
                fontweight='bold' if i==0 else 'normal')

    # Right: MCC and F1 comparison (zoomed in)
    width = 0.35
    bars_m = ax2.bar(x - width/2, mccs, width, label='MCC', color=C_PINK, edgecolor='black', linewidth=0.5)
    bars_f = ax2.bar(x + width/2, f1s, width, label='F1', color=C_ORANGE, edgecolor='black', linewidth=0.5)
    bars_m[0].set_edgecolor(C_PINK); bars_m[0].set_linewidth(2)
    bars_f[0].set_edgecolor(C_ORANGE); bars_f[0].set_linewidth(2)

    ax2.set_xticks(x)
    ax2.set_xticklabels(wfs, fontsize=10)
    ax2.set_ylabel('Score', fontsize=12)
    ax2.set_title('(b) MCC & F1 by Weight Function', fontsize=12, fontweight='bold')
    ax2.set_ylim(0.32, 0.48)
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT / 'sp_weight_functions.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUT / 'sp_weight_functions.pdf', bbox_inches='tight')
    print(f'Saved: {OUT}/sp_weight_functions.png/pdf')
    plt.close()


# ============================================================
# Fig.5: Freeze point analysis
# ============================================================
def draw_freeze_analysis():
    freeze_pts = [1, 2, 3, 4, 5, 10, 15, 20]
    aucs_20ep = [0.7726, 0.7799, 0.7825, 0.7832, 0.7839, 0.7781, 0.7716, 0.7659]
    v3_baseline = 0.7753

    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.plot(freeze_pts, aucs_20ep, 'o-', color=C_BLUE, linewidth=2.5, markersize=9, label='DIG-MoE (20 epochs)', zorder=3)
    ax.axhline(y=v3_baseline, color=C_RED, linestyle='--', linewidth=1.5, label=f'Indep-MoE baseline (AUC={v3_baseline})', alpha=0.7)

    # Highlight optimal
    ax.plot(5, 0.7839, 'o', color=C_GREEN, markersize=14, zorder=4, markeredgecolor='black', markeredgewidth=2)
    ax.annotate('freeze=5 (optimal)\nAUC=0.7839', xy=(5, 0.7839),
                xytext=(8, 0.7845), fontsize=10, fontweight='bold',
                arrowprops=dict(arrowstyle='->', lw=2, color=C_GREEN),
                bbox=dict(boxstyle='round', facecolor='#DDF0E8', edgecolor=C_GREEN))

    # Zones
    ax.axvspan(0.5, 4.5, alpha=0.05, color='orange')
    ax.axvspan(5.5, 20.5, alpha=0.05, color='red')
    ax.text(2.5, 0.770, 'Under-trained\nencoder', ha='center', fontsize=8, color='orange', alpha=0.8)
    ax.text(14, 0.770, 'Gradient\nconflict', ha='center', fontsize=8, color=C_RED, alpha=0.8)

    ax.set_xlabel('Freeze Epoch', fontsize=12)
    ax.set_ylabel('AUC', fontsize=12)
    ax.set_title('Shared Encoder Freeze Point Analysis', fontsize=12, fontweight='bold')
    ax.set_xticks(freeze_pts)
    ax.set_ylim(0.762, 0.788)
    ax.legend(loc='lower left', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT / 'sp_freeze_analysis.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUT / 'sp_freeze_analysis.pdf', bbox_inches='tight')
    print(f'Saved: {OUT}/sp_freeze_analysis.png/pdf')
    plt.close()


# ============================================================
# Fig.6: Gradient conflict (Pooled vs SP)
# ============================================================
def draw_gradient_conflict():
    json_path = DATA / 'sp_gradient_conflict_results.json'
    if not json_path.exists():
        print(f'SKIP gradient: {json_path} not found')
        return

    with open(json_path) as f:
        data = json.load(f)

    families = ['ReLink', 'AEEEM', 'JIRA', 'PROMISE', 'Kamei']
    fam_colors = {'ReLink': '#7884B4', 'AEEEM': '#C57B9B', 'JIRA': '#27956F',
                  'PROMISE': '#E8BE5D', 'Kamei': '#D98873'}

    plot_families = ['JIRA', 'AEEEM', 'PROMISE']
    line_styles = {
        'JIRA': ('-', 'o'), 'AEEEM': ('--', 's'), 'PROMISE': (':', '^')
    }

    # ── Fig.11: Conflict rate bar chart ──
    fig, ax1 = plt.subplots(figsize=(8, 5.5))

    pooled_crs = []
    sp_crs = []
    for fam in families:
        if fam not in data:
            pooled_crs.append(0); sp_crs.append(0)
            continue
        pooled_crs.append(np.mean([h['conflict_rate'] for h in data[fam]['pooled']]) * 100)
        sp_shared = [h for h in data[fam]['sp'] if not h.get('frozen', False)]
        sp_crs.append(np.mean([h['conflict_rate'] for h in sp_shared]) * 100 if sp_shared else 0)

    x = np.arange(len(families))
    width = 0.35
    bars_p = ax1.bar(x - width/2, pooled_crs, width, label='Pooled Model', color=C_RED, edgecolor='black', linewidth=0.5)
    bars_s = ax1.bar(x + width/2, sp_crs, width, label='SP Shared Phase', color=C_BLUE, edgecolor='black', linewidth=0.5)

    for bar, val in zip(bars_p, pooled_crs):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 0.8, f'{val:.1f}%',
                 ha='center', va='bottom', fontsize=9, fontweight='bold', color=C_RED)
    for bar, val in zip(bars_s, sp_crs):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 0.8, f'{val:.1f}%',
                 ha='center', va='bottom', fontsize=9, fontweight='bold', color=C_BLUE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(families, fontsize=11)
    ax1.set_ylabel('Gradient Conflict Rate (%)', fontsize=12)
    ax1.set_title('Gradient Conflict Rate: Pooled vs DIG-MoE', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim(0, 65)

    plt.tight_layout()
    fig.savefig(OUT / 'sp_conflict_rate.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUT / 'sp_conflict_rate.pdf', bbox_inches='tight')
    print(f'Saved: {OUT}/sp_conflict_rate.png/pdf')
    plt.close()

    # ── Fig.12: Training dynamics (conflict rate + cosine similarity) ──
    fig, (ax2, ax3) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left: conflict rate over epochs
    for fam_name in plot_families:
        if fam_name not in data:
            continue
        ls, mk = line_styles[fam_name]
        fc = fam_colors[fam_name]
        h_p = data[fam_name]['pooled']
        epochs_p = [h['epoch'] for h in h_p]
        cr_p = [h['conflict_rate'] * 100 for h in h_p]
        ax2.plot(epochs_p, cr_p, ls, color=fc, linewidth=1.8,
                 label=f'{fam_name} Pooled', alpha=0.7, marker=mk, markersize=6)
        h_s = data[fam_name]['sp']
        sp_shared = [h for h in h_s if not h.get('frozen', False)]
        epochs_s = [h['epoch'] for h in sp_shared] + [5]
        cr_s = [h['conflict_rate'] * 100 for h in sp_shared] + [0]
        ax2.plot(epochs_s, cr_s, '-', color=C_BLUE, linewidth=1.8,
                 label=f'{fam_name} SP' if fam_name == plot_families[0] else '',
                 alpha=0.6, marker=mk, markersize=6,
                 markerfacecolor='none', markeredgecolor=C_BLUE, markeredgewidth=1.5)

    ax2.axvline(x=5, color='gray', linestyle=':', alpha=0.7)
    ax2.fill_betweenx([0, 70], 5, 20, alpha=0.08, color=C_GREEN)
    ax2.axhline(y=0, xmin=0.28, xmax=1.0, color=C_BLUE, linestyle='--', linewidth=2, alpha=0.5)

    ax2.set_xlabel('Training Epoch', fontsize=12)
    ax2.set_ylabel('Conflict Rate (%)', fontsize=12)
    ax2.set_title('(a) Conflict Rate Over Training', fontsize=12, fontweight='bold')
    ax2.set_ylim(-5, 75)
    ax2.legend(fontsize=8.5, loc='upper right', ncol=1)
    ax2.grid(True, alpha=0.3)

    # Right: cosine similarity over epochs
    for fam_name in plot_families:
        if fam_name not in data:
            continue
        ls, mk = line_styles[fam_name]
        fc = fam_colors[fam_name]
        h_p = data[fam_name]['pooled']
        epochs_p = [h['epoch'] for h in h_p]
        cos_p = [h['mean_cosine'] for h in h_p]
        ax3.plot(epochs_p, cos_p, ls, color=fc, linewidth=2,
                 label=f'{fam_name} Pooled', alpha=0.7, marker=mk, markersize=6)
        h_s = data[fam_name]['sp']
        sp_shared = [h for h in h_s if not h.get('frozen', False)]
        epochs_s = [h['epoch'] for h in sp_shared] + [5]
        cos_s = [h['mean_cosine'] for h in sp_shared] + [0]
        ax3.plot(epochs_s, cos_s, '-', color=C_BLUE, linewidth=2,
                 label=f'{fam_name} SP' if fam_name == plot_families[0] else '',
                 alpha=0.6, marker=mk, markersize=7,
                 markerfacecolor='none', markeredgecolor=C_BLUE, markeredgewidth=1.5)

    ax3.axvline(x=5, color='gray', linestyle=':', alpha=0.7)
    ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3, linewidth=0.5)
    ax3.fill_betweenx([-1, 1], 5, 20, alpha=0.08, color=C_GREEN)
    ax3.axhline(y=0, xmin=0.28, xmax=1.0, color=C_BLUE, linestyle='--', linewidth=2, alpha=0.5)

    ax3.set_xlabel('Training Epoch', fontsize=12)
    ax3.set_ylabel('Mean Pairwise Cosine Similarity', fontsize=12)
    ax3.set_title('(b) Gradient Alignment Over Training', fontsize=12, fontweight='bold')
    ax3.set_ylim(-1.0, 1.0)
    ax3.legend(fontsize=8.5, loc='upper right', ncol=1)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT / 'sp_gradient_dynamics.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUT / 'sp_gradient_dynamics.pdf', bbox_inches='tight')
    print(f'Saved: {OUT}/sp_gradient_dynamics.png/pdf')
    plt.close()


# ============================================================
# Fig.7: Noise injection robustness
# ============================================================
def draw_noise_injection():
    csv_path = DATA / 'sp_noise_results.csv'
    if not csv_path.exists():
        print(f'SKIP noise: {csv_path} not found')
        return

    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            rows.append(r)

    conditions = [
        (0, 'none', 'Clean'),
        (1, 'label_shuffle', '+1 Label'),
        (2, 'label_shuffle', '+2 Label'),
        (1, 'random_feat', '+1 Random'),
        (2, 'random_feat', '+2 Random'),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left: AUC trend lines
    for method, auc_key, color, marker in [
        ('DIG-MoE', 'sp_auc', C_BLUE, 'o'),
        ('AllSourceNN', 'allnn_auc', C_RED, 's')
    ]:
        means = []
        for nc, nt, label in conditions:
            recs = [r for r in rows if int(r['noise_count']) == nc and r['noise_type'] == nt]
            means.append(np.mean([float(r[auc_key]) for r in recs]) if recs else 0)
        ax1.plot(range(len(conditions)), means, f'-{marker}', color=color, linewidth=2,
                markersize=8, label=method, zorder=3)

    ax1.set_xticks(range(len(conditions)))
    ax1.set_xticklabels([c[2] for c in conditions], fontsize=9, rotation=15)
    ax1.set_ylabel('AUC', fontsize=12)
    ax1.set_title('(a) AUC Under Noise Injection', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0.72, 0.82)

    # Right: DIS gate weight on noise sources
    noise_rows = [r for r in rows if int(r['noise_count']) > 0]
    label_ws = [float(r['avg_noise_weight']) for r in noise_rows if r['noise_type'] == 'label_shuffle']
    random_ws = [float(r['avg_noise_weight']) for r in noise_rows if r['noise_type'] == 'random_feat']

    # Compute clean source weights for reference
    # Approximate: for n sources, uniform = 1/n. With DIS, most sources get w > eps
    avg_n_sources = 5
    uniform_weight = 1.0 / avg_n_sources

    categories = ['Normal Source\n(uniform ref)', 'Noise: Label\nShuffle', 'Noise: Random\nFeatures']
    weight_means = [uniform_weight, np.mean(label_ws) if label_ws else 0, np.mean(random_ws) if random_ws else 0]
    bar_colors = [C_GREEN, C_ORANGE, C_RED]

    ax2.bar(range(len(categories)), weight_means, color=bar_colors, edgecolor='black', linewidth=0.5, width=0.5)
    ax2.set_xticks(range(len(categories)))
    ax2.set_xticklabels(categories, fontsize=9)
    ax2.set_ylabel('DIS Gate Weight', fontsize=12)
    ax2.set_title('(b) Noise Source Gate Weights', fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)

    ax2.set_ylim(0, max(weight_means) * 1.25)
    ax2.axhline(y=0.05, color='gray', linestyle=':', alpha=0.5)
    ax2.text(0.5, 0.07, 'ε floor = 0.05', fontsize=10, color='#333333', ha='center', fontweight='bold')

    for i, v in enumerate(weight_means):
        ax2.text(i, v + 0.003, f'{v:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    fig.savefig(OUT / 'sp_noise_injection.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUT / 'sp_noise_injection.pdf', bbox_inches='tight')
    print(f'Saved: {OUT}/sp_noise_injection.png/pdf')
    plt.close()


# ============================================================
# Fig.8: NTR comparison
# ============================================================
def draw_ntr():
    csv_path = DATA / 'sp_ntr_summary.csv'
    if not csv_path.exists():
        print(f'SKIP NTR: {csv_path} not found')
        return

    methods = []
    ntrs = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            methods.append(r['method'])
            ntrs.append(float(r['ntr']) * 100)

    # Sort by NTR ascending
    order = np.argsort(ntrs)
    methods = [methods[i] for i in order]
    ntrs = [ntrs[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 5))

    colors = [C_BLUE if m == 'DIG-MoE' else (C_PURPLE if m == 'Indep-MoE' else '#999999') for m in methods]
    bars = ax.barh(range(len(methods)), ntrs, color=colors, edgecolor='black', linewidth=0.5, height=0.6)

    # Highlight SP
    for i, m in enumerate(methods):
        if m == 'DIG-MoE':
            bars[i].set_edgecolor(C_BLUE)
            bars[i].set_linewidth(2.5)

    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=10)
    ax.set_xlabel('Negative Transfer Rate (%)', fontsize=12)
    ax.set_title('NTR Comparison (Lower is Better)', fontsize=12, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)

    for i, v in enumerate(ntrs):
        ax.text(v + 0.5, i, f'{v:.0f}%', va='center', fontsize=9,
                fontweight='bold' if methods[i] in ['DIG-MoE', 'Indep-MoE'] else 'normal')

    ax.axvline(x=50, color='gray', linestyle=':', alpha=0.5)

    plt.tight_layout()
    fig.savefig(OUT / 'sp_ntr.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUT / 'sp_ntr.pdf', bbox_inches='tight')
    print(f'Saved: {OUT}/sp_ntr.png/pdf')
    plt.close()


# ============================================================
# Fig.10: DIS-Divergence Correlation + Gate Weight Heatmap
# ============================================================
def draw_dis_divergence():
    from scipy.stats import spearmanr

    GROUPS = {
        "ReLink": ["apache", "safe", "zxing"],
        "AEEEM": ["equinox", "jdt", "lucene", "mylyn", "pde"],
        "JIRA": ["activemq-5.2.0", "derby-10.2.1.6", "groovy-1_5_7",
                 "hbase-0.94.0", "hive-0.9.0", "jruby-1.1", "wicket-1.3.0.a-1"],
        "PROMISE": ["ant-1.3", "ivy-2.0", "jedit-4.1", "log4j-1.0",
                    "synapse-1.2", "tomcat", "xalan-2.4"],
        "Kamei": ["bugzilla", "columba", "postgres"],
    }

    with open(DATA / 'dis_divergence_correlation.json') as f:
        records = json.load(f)

    fam_colors = {'ReLink': '#7884B4', 'AEEEM': '#C57B9B', 'JIRA': '#27956F',
                  'PROMISE': '#E8BE5D', 'Kamei': '#D98873'}
    fam_markers = {'ReLink': 'o', 'AEEEM': 's', 'JIRA': '^',
                   'PROMISE': 'D', 'Kamei': 'v'}

    all_dis = [r['DIS'] for r in records]
    all_a = [r['A_distance'] for r in records]
    all_mmd = [r['MMD'] for r in records]

    # ── Fig.9: DIS correlation scatter plots (2 panels) ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    for fam in GROUPS:
        recs = [r for r in records if r['dataset'] == fam]
        dis = [r['DIS'] for r in recs]
        a_dist = [r['A_distance'] for r in recs]
        ax1.scatter(a_dist, dis, c=fam_colors[fam], marker=fam_markers[fam],
                    s=60, alpha=0.7, label=fam, edgecolors='black', linewidths=0.5)

    sp_r, sp_p = spearmanr(all_a, all_dis)
    z = np.polyfit(all_a, all_dis, 1)
    p = np.poly1d(z)
    x_fit = np.linspace(min(all_a), max(all_a), 100)
    ax1.plot(x_fit, p(x_fit), '--', color='gray', linewidth=1.5)
    ax1.set_xlabel('Proxy A-distance', fontsize=12)
    ax1.set_ylabel('DIS', fontsize=12)
    ax1.set_title(f'(a) DIS vs A-distance\n'
                  f'Spearman rho = {sp_r:.3f} (p < 1e-60)',
                  fontsize=11, fontweight='bold')
    ax1.legend(fontsize=9, loc='lower right')
    ax1.grid(True, alpha=0.3)

    for fam in GROUPS:
        recs = [r for r in records if r['dataset'] == fam]
        dis = [r['DIS'] for r in recs]
        mmd = [r['MMD'] for r in recs]
        ax2.scatter(mmd, dis, c=fam_colors[fam], marker=fam_markers[fam],
                    s=60, alpha=0.7, label=fam, edgecolors='black', linewidths=0.5)

    sp_r2, sp_p2 = spearmanr(all_mmd, all_dis)
    z2 = np.polyfit(all_mmd, all_dis, 1)
    p2 = np.poly1d(z2)
    x_fit2 = np.linspace(min(all_mmd), max(all_mmd), 100)
    ax2.plot(x_fit2, p2(x_fit2), '--', color='gray', linewidth=1.5)
    ax2.set_xlabel('MMD Distance', fontsize=12)
    ax2.set_ylabel('DIS', fontsize=12)
    ax2.set_title(f'(b) DIS vs MMD\n'
                  f'Spearman rho = {sp_r2:.3f} (p = {sp_p2:.2e})',
                  fontsize=11, fontweight='bold')
    ax2.legend(fontsize=9, loc='lower right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT / 'sp_dis_correlation.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUT / 'sp_dis_correlation.pdf', bbox_inches='tight')
    print(f'Saved: {OUT}/sp_dis_correlation.png/pdf')
    plt.close()

    # ── Fig.10: Gate weight heatmap (JIRA) ──
    fig, ax = plt.subplots(figsize=(8, 6.5))
    jira_names = GROUPS['JIRA']
    n = len(jira_names)
    weight_matrix = np.zeros((n, n))
    for r in records:
        if r['dataset'] == 'JIRA':
            si = jira_names.index(r['source'])
            ti = jira_names.index(r['target'])
            weight_matrix[si, ti] = r['weight']

    short_names = [nm.split('-')[0][:8] for nm in jira_names]
    im = ax.imshow(weight_matrix, cmap='YlGn', aspect='equal', vmin=0, vmax=0.8)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(short_names, rotation=45, ha='right', fontsize=11)
    ax.set_yticklabels(short_names, fontsize=11)
    ax.set_xlabel('Target', fontsize=12)
    ax.set_ylabel('Source', fontsize=12)
    ax.set_title('DIS Gating Weights (JIRA)\nDarker = higher weight = more similar',
                 fontsize=12, fontweight='bold')

    for i in range(n):
        for j in range(n):
            if i != j:
                val = weight_matrix[i, j]
                color = 'white' if val > 0.5 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                        fontsize=10, color=color, fontweight='bold')
            else:
                ax.text(j, i, '--', ha='center', va='center',
                        fontsize=11, color='gray')

    plt.colorbar(im, ax=ax, shrink=0.85, label='Weight')

    plt.tight_layout()
    fig.savefig(OUT / 'sp_dis_heatmap.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUT / 'sp_dis_heatmap.pdf', bbox_inches='tight')
    print(f'Saved: {OUT}/sp_dis_heatmap.png/pdf')
    plt.close()


# ============================================================
# Fig.9: Domain Gap vs Freeze Epoch (dual-axis)
# ============================================================
def draw_domain_gap():
    csv_path = DATA / 'sp_domain_gap_summary.csv'
    if not csv_path.exists():
        print(f'SKIP domain gap: {csv_path} not found')
        return

    freezes, gaps, aucs = [], [], []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            freezes.append(int(r['freeze']))
            gaps.append(float(r['mean_domain_gap']))
            aucs.append(float(r['mean_auc']))

    fig, ax1 = plt.subplots(figsize=(8, 4.5))

    # Left axis: domain gap
    color_gap = C_RED
    ax1.plot(freezes, gaps, 'o-', color=color_gap, linewidth=2, markersize=8,
             label='Domain Gap', zorder=3)
    ax1.set_xlabel('Freeze Epoch', fontsize=12)
    ax1.set_ylabel('Domain Gap (Discriminator AUC)', fontsize=11, color=color_gap)
    ax1.tick_params(axis='y', labelcolor=color_gap)
    ax1.set_xticks(freezes)

    gap_range = max(gaps) - min(gaps)
    ax1.set_ylim(min(gaps) - gap_range * 0.3, max(gaps) + gap_range * 0.3)

    # Right axis: AUC
    ax2 = ax1.twinx()
    color_auc = C_BLUE
    ax2.plot(freezes, aucs, 's--', color=color_auc, linewidth=2, markersize=8,
             label='Mean AUC', zorder=3)
    ax2.set_ylabel('Mean AUC', fontsize=11, color=color_auc)
    ax2.tick_params(axis='y', labelcolor=color_auc)

    auc_range = max(aucs) - min(aucs)
    ax2.set_ylim(min(aucs) - auc_range * 0.3, max(aucs) + auc_range * 0.3)

    # Sweet spot annotation
    best_idx = aucs.index(max(aucs))
    ax1.axvline(x=freezes[best_idx], color='gray', linestyle=':', alpha=0.6, linewidth=1.5)
    ax1.annotate(f'Sweet spot (F={freezes[best_idx]})',
                 xy=(freezes[best_idx], gaps[best_idx]),
                 xytext=(freezes[best_idx] + 3, gaps[best_idx] - gap_range * 0.15),
                 fontsize=9, color='gray',
                 arrowprops=dict(arrowstyle='->', color='gray', lw=1.2))

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=9,
               framealpha=0.9)

    ax1.set_title('Domain Gap and AUC vs Freeze Epoch', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT / 'sp_domain_gap.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUT / 'sp_domain_gap.pdf', bbox_inches='tight')
    print(f'Saved: {OUT}/sp_domain_gap.png/pdf')
    plt.close()


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    draw_architecture()
    draw_ablation()
    draw_sensitivity()
    draw_weight_functions()
    draw_freeze_analysis()
    draw_gradient_conflict()
    draw_noise_injection()
    draw_ntr()
    draw_dis_divergence()
    draw_domain_gap()
    print('\nAll DIG-MoE figures generated.')
