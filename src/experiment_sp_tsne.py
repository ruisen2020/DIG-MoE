"""SP-DiMoE t-SNE feature space visualization.

Four-panel visualization for 2 representative tasks:
  (a) Original features — source/target not aligned
  (b) Pooled AllSourceMMD — globally aligned but boundary mixed
  (c) Indep-MoE Per-Expert — locally aligned per-source
  (d) SP-DiMoE Shared Encoder — jointly aligned, private separation

Usage:
  python3 experiment_sp_tsne.py
"""
import sys, os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '.')
from experiment_moe import (load_all, smote, dics_auc, DefectDNN,
                             mmd_loss, PAPER_PROJECT_GROUPS)
from experiment_sp_tuning import SharedPrivateModel, train_shared_private

DATA_DIR = 'data/paper25'
GROUPS = PAPER_PROJECT_GROUPS


def train_pooled_model(sources_balanced, tX, in_d, seed):
    all_sX = np.vstack([s[0] for s in sources_balanced.values()])
    all_sy = np.concatenate([s[1] for s in sources_balanced.values()])

    torch.manual_seed(seed)
    model = DefectDNN(in_d)
    model.train()
    opt = optim.Adam(model.parameters(), lr=1e-3)
    bce = nn.BCELoss()
    loader = DataLoader(TensorDataset(
        torch.tensor(all_sX, dtype=torch.float32),
        torch.tensor(all_sy, dtype=torch.float32)), batch_size=64, shuffle=True)
    tgt_T = torch.tensor(tX, dtype=torch.float32)

    for ep in range(20):
        for bX, by in loader:
            opt.zero_grad()
            p = model(bX)
            ls = bce(p, by)
            sf = model.features(bX)
            ti = torch.randperm(len(tgt_T))[:64]
            tf = model.features(tgt_T[ti])
            ls = ls + 0.5 * mmd_loss(sf, tf, 1.0 / sf.size(1))
            ls.backward()
            opt.step()

    return model


def train_dimoe_experts(sources_balanced, tX, in_d, seed):
    models = {}
    for sn, (sx, sy) in sources_balanced.items():
        if len(sx) < 8:
            continue
        torch.manual_seed(seed)
        model = DefectDNN(in_d)
        model.train()
        opt = optim.Adam(model.parameters(), lr=1e-3)
        bce = nn.BCELoss()
        loader = DataLoader(TensorDataset(
            torch.tensor(sx, dtype=torch.float32),
            torch.tensor(sy, dtype=torch.float32)), batch_size=64, shuffle=True)
        tgt_T = torch.tensor(tX, dtype=torch.float32)

        for ep in range(20):
            for bX, by in loader:
                opt.zero_grad()
                p = model(bX)
                ls = bce(p, by)
                sf = model.features(bX)
                ti = torch.randperm(len(tgt_T))[:64]
                tf = model.features(tgt_T[ti])
                ls = ls + 0.5 * mmd_loss(sf, tf, 1.0 / sf.size(1))
                ls.backward()
                opt.step()

        models[sn] = model
    return models


def train_sp_model(sources_balanced, scaled, target_X, in_d, source_names, seed):
    rng = np.random.RandomState(seed)
    clusters = []
    dis_weights = []
    valid_names = []
    for sn in source_names:
        if sn not in sources_balanced:
            continue
        sx, sy = sources_balanced[sn]
        if len(sx) < 8:
            continue
        clusters.append((sx, sy))
        au = dics_auc(scaled[sn][0], target_X, rng)
        dis_weights.append(max(0.05, 1.0 - 2 * abs(au - 0.5)))
        valid_names.append(sn)

    if not clusters:
        return None, valid_names

    torch.manual_seed(seed)
    model = SharedPrivateModel(in_d, len(clusters), hid=128, private_hid=64)
    train_shared_private(model, clusters, dis_weights, epochs=20, freeze_after=5)
    return model, valid_names


def extract_features(model, X):
    model.eval()
    with torch.no_grad():
        return model.features(torch.tensor(X, dtype=torch.float32)).numpy()


def extract_sp_shared_features(model, X):
    model.eval()
    with torch.no_grad():
        return model.shared(torch.tensor(X, dtype=torch.float32)).numpy()


def main():
    print("=" * 70)
    print("SP-DiMoE t-SNE FEATURE SPACE VISUALIZATION")
    print("=" * 70)

    all_proj = load_all(DATA_DIR)

    tasks = [
        ('AEEEM', 'equinox'),
        ('JIRA', 'derby-10.2.1.6'),
    ]

    fig, axes = plt.subplots(len(tasks), 4, figsize=(22, 5 * len(tasks)))
    if len(tasks) == 1:
        axes = axes.reshape(1, -1)

    source_colors = ['#7884B4', '#C57B9B', '#27956F', '#E8BE5D', '#D98873', '#8068B0']
    target_color = '#FF4444'
    markers_list = ['o', 's', '^', 'D', 'v', 'p']

    for row, (ds_name, target_name) in enumerate(tasks):
        avail = [n for n in GROUPS[ds_name] if n in all_proj]
        if target_name not in avail:
            continue

        print(f"\n--- {ds_name}, target={target_name} ({len(avail)-1} sources) ---")

        allX = np.vstack([all_proj[n][0] for n in avail])
        sc = MinMaxScaler().fit(allX)
        scaled = {n: (sc.transform(all_proj[n][0]), all_proj[n][1]) for n in avail}

        target_X, target_y = scaled[target_name]
        source_names = [n for n in avail if n != target_name]
        in_d = target_X.shape[1]

        rng = np.random.RandomState(42)
        balanced = {n: smote(X, y, rng) for n, (X, y) in scaled.items()
                    if n != target_name}

        max_per = 200
        sub_sources = {}
        for sn in source_names:
            sx, sy = scaled[sn]
            if len(sx) > max_per:
                idx = rng.choice(len(sx), max_per, replace=False)
                sub_sources[sn] = (sx[idx], sy[idx])
            else:
                sub_sources[sn] = (sx, sy)

        tX_sub = target_X[:max_per] if len(target_X) > max_per else target_X

        labels = []
        for sn in source_names:
            labels.extend([sn[:10]] * len(sub_sources[sn][0]))
        labels.extend(['TARGET'] * len(tX_sub))

        unique_labels = sorted(set(labels))
        color_map = {}
        marker_map = {}
        si = 0
        for lb in unique_labels:
            if lb == 'TARGET':
                color_map[lb] = target_color
                marker_map[lb] = '*'
            else:
                color_map[lb] = source_colors[si % len(source_colors)]
                marker_map[lb] = markers_list[si % len(markers_list)]
                si += 1

        # (a) Original features
        print("  (a) Original features...")
        all_X_orig = np.vstack([sub_sources[sn][0] for sn in source_names] + [tX_sub])
        tsne_orig = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(all_X_orig)

        # (b) Pooled AllSourceMMD
        print("  (b) Pooled AllSourceMMD...")
        pooled_model = train_pooled_model(balanced, target_X, in_d, seed=42)
        feats_pooled = [extract_features(pooled_model, sub_sources[sn][0]) for sn in source_names]
        feats_pooled.append(extract_features(pooled_model, tX_sub))
        tsne_pooled = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(np.vstack(feats_pooled))

        # (c) Indep-MoE Per-Expert (best expert features)
        print("  (c) Indep-MoE Per-Expert...")
        experts = train_dimoe_experts(balanced, target_X, in_d, seed=42)
        best_sn, best_w = None, -1
        for sn in source_names:
            if sn in experts:
                rng2 = np.random.RandomState(42)
                au = dics_auc(scaled[sn][0], target_X, rng2)
                w = max(0.05, 1.0 - 2 * abs(au - 0.5))
                if w > best_w:
                    best_w = w
                    best_sn = sn

        if best_sn and best_sn in experts:
            feats_dimoe = []
            for sn in source_names:
                if sn in experts:
                    feats_dimoe.append(extract_features(experts[sn], sub_sources[sn][0]))
                else:
                    feats_dimoe.append(extract_features(experts[best_sn], sub_sources[sn][0]))
            feats_dimoe.append(extract_features(experts[best_sn], tX_sub))
        else:
            feats_dimoe = feats_pooled
        tsne_dimoe = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(np.vstack(feats_dimoe))

        # (d) SP-DiMoE Shared Encoder features
        print("  (d) SP-DiMoE Shared Encoder...")
        sp_model, sp_valid = train_sp_model(balanced, scaled, target_X, in_d, source_names, seed=42)
        if sp_model is not None:
            feats_sp = [extract_sp_shared_features(sp_model, sub_sources[sn][0]) for sn in source_names]
            feats_sp.append(extract_sp_shared_features(sp_model, tX_sub))
        else:
            feats_sp = feats_pooled
        tsne_sp = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(np.vstack(feats_sp))

        # Draw 4 panels
        panel_data = [
            (tsne_orig, f'(a) Original Features\n({ds_name}, target={target_name[:10]})'),
            (tsne_pooled, f'(b) Pooled AllSourceMMD\n(global alignment)'),
            (tsne_dimoe, f'(c) Indep-MoE Per-Expert\n(local alignment)'),
            (tsne_sp, f'(d) SP-DiMoE Shared Encoder\n(joint alignment + private heads)'),
        ]

        for col, (tsne_data, title) in enumerate(panel_data):
            ax = axes[row, col]
            for lb in unique_labels:
                mask = np.array(labels) == lb
                ax.scatter(tsne_data[mask, 0], tsne_data[mask, 1],
                          c=color_map[lb], marker=marker_map[lb],
                          s=30 if lb != 'TARGET' else 50,
                          alpha=0.6, edgecolors='none',
                          label=lb)
            ax.set_title(title, fontsize=10, fontweight='bold')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.legend(fontsize=6, loc='best', markerscale=1.2)

        print(f"  Done: {target_name}")

    plt.tight_layout()
    fig.savefig('figures/sp_tsne.png', dpi=300, bbox_inches='tight')
    fig.savefig('figures/sp_tsne.pdf', bbox_inches='tight')
    print(f'\nSaved: figures/sp_tsne.png/pdf')
    plt.close()


if __name__ == "__main__":
    main()
