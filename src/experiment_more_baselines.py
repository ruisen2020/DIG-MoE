"""More baselines from ASCSA & MASTER papers.

Methods:
  CORAL        — Correlation alignment (Sun & Saenko 2016)
  DeepCORAL    — DNN + CORAL loss
  JMMD         — DNN + Joint MMD (Long et al. 2017)
  CFPS         — Collaborative filtering project selection (Sun et al. 2021)
  eCPDP        — Early CPDP: SVD alignment + LR (Kwon et al. 2021)

Usage:
  python3 experiment_more_baselines.py [--repeats 30]
"""
import sys, os, csv, time, warnings, argparse
warnings.filterwarnings("ignore")
import numpy as np
from collections import defaultdict
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import roc_auc_score, matthews_corrcoef, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import f_classif
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, '.')
from experiment_moe import (load_all, smote, DefectDNN, mmd_loss,
                             PAPER_PROJECT_GROUPS)

DATA_DIR = 'data/paper25'
GROUPS = PAPER_PROJECT_GROUPS


# ============================================================
# CORAL: CORrelation ALignment
# ============================================================
def coral_transform(Xs, Xt):
    """Align source covariance to target covariance."""
    ns, d = Xs.shape
    nt = Xt.shape[0]

    Cs = np.cov(Xs, rowvar=False) + np.eye(d) * 1e-6
    Ct = np.cov(Xt, rowvar=False) + np.eye(d) * 1e-6

    try:
        Cs_half_inv = np.real(np.linalg.matrix_power(
            np.linalg.cholesky(Cs), -1))
        Ct_half = np.real(np.linalg.cholesky(Ct))
        Xs_new = Xs @ Cs_half_inv @ Ct_half
    except np.linalg.LinAlgError:
        # Fallback: whitening + recoloring
        Us, Ss, _ = np.linalg.svd(Cs)
        Ut, St, _ = np.linalg.svd(Ct)
        Ss = np.maximum(Ss, 1e-6)
        St = np.maximum(St, 1e-6)
        Xs_white = (Xs - Xs.mean(0)) @ Us @ np.diag(1.0 / np.sqrt(Ss))
        Xs_new = Xs_white @ np.diag(np.sqrt(St)) @ Ut.T + Xt.mean(0)

    return Xs_new.astype(np.float32)


def run_coral(sX, sy, tX, ty, rng):
    """CORAL + LogisticRegression."""
    sX_aligned = coral_transform(sX, tX)
    clf = LogisticRegression(max_iter=500, C=1.0,
                             random_state=rng.randint(0, 100000))
    try:
        clf.fit(sX_aligned, sy)
        return clf.predict_proba(tX)[:, 1]
    except:
        return np.full(len(tX), 0.5)


# ============================================================
# Deep CORAL: DNN + CORAL loss
# ============================================================
def coral_loss(sf, tf):
    """CORAL loss between source and target feature activations."""
    d = sf.size(1)
    ns, nt = sf.size(0), tf.size(0)
    if ns < 2 or nt < 2:
        return torch.tensor(0.0)

    sf_c = sf - sf.mean(0, keepdim=True)
    tf_c = tf - tf.mean(0, keepdim=True)
    cs = (sf_c.T @ sf_c) / (ns - 1)
    ct = (tf_c.T @ tf_c) / (nt - 1)
    loss = ((cs - ct) ** 2).sum() / (4 * d * d)
    return loss


def run_deep_coral(sX, sy, tX, ty, seed, lam=0.5):
    """DNN with CORAL loss for domain adaptation."""
    in_d = sX.shape[1]
    torch.manual_seed(seed)
    model = DefectDNN(in_d)
    model.train()
    opt_m = optim.Adam(model.parameters(), lr=1e-3)
    bce = nn.BCELoss()
    loader = DataLoader(TensorDataset(
        torch.tensor(sX, dtype=torch.float32),
        torch.tensor(sy, dtype=torch.float32)), batch_size=64, shuffle=True)
    tgt_T = torch.tensor(tX, dtype=torch.float32)

    for ep in range(20):
        for bX, by in loader:
            opt_m.zero_grad()
            p = model(bX)
            ls = bce(p, by)
            sf = model.features(bX)
            ti = torch.randperm(len(tgt_T))[:min(64, len(tgt_T))]
            tf = model.features(tgt_T[ti])
            ls = ls + lam * coral_loss(sf, tf)
            ls.backward()
            opt_m.step()

    model.eval()
    with torch.no_grad():
        return model(tgt_T).numpy()


# ============================================================
# JMMD: Joint Maximum Mean Discrepancy
# ============================================================
def jmmd_loss(features_s, features_t, preds_s, preds_t, gamma=1.0):
    """Joint MMD: MMD on (features || predictions)."""
    sf = torch.cat([features_s, preds_s.unsqueeze(1)], dim=1)
    tf = torch.cat([features_t, preds_t.unsqueeze(1)], dim=1)
    return mmd_loss(sf, tf, gamma)


def run_jmmd(sX, sy, tX, ty, seed, lam=0.5):
    """DNN with Joint MMD loss."""
    in_d = sX.shape[1]
    torch.manual_seed(seed)
    model = DefectDNN(in_d)
    model.train()
    opt_m = optim.Adam(model.parameters(), lr=1e-3)
    bce = nn.BCELoss()
    loader = DataLoader(TensorDataset(
        torch.tensor(sX, dtype=torch.float32),
        torch.tensor(sy, dtype=torch.float32)), batch_size=64, shuffle=True)
    tgt_T = torch.tensor(tX, dtype=torch.float32)

    for ep in range(20):
        for bX, by in loader:
            opt_m.zero_grad()
            p = model(bX)
            ls = bce(p, by)
            sf = model.features(bX)
            ti = torch.randperm(len(tgt_T))[:min(64, len(tgt_T))]
            tf = model.features(tgt_T[ti])
            p_t = model(tgt_T[ti])
            g = 1.0 / (sf.size(1) + 1)
            ls = ls + lam * jmmd_loss(sf, tf, p, p_t, g)
            ls.backward()
            opt_m.step()

    model.eval()
    with torch.no_grad():
        return model(tgt_T).numpy()


# ============================================================
# CFPS: Collaborative Filtering based Project Selection
# ============================================================
def run_cfps(source_data, tX, ty, rng, top_k=None):
    """CFPS: select top-K sources by collaborative filtering scores, then LR."""
    M = len(source_data)
    if M == 0:
        return np.full(len(tX), 0.5)

    # Step 1: Similarity scores (source stats vs target stats)
    target_profile = np.concatenate([np.mean(tX, 0), np.std(tX, 0)])
    simi_scores = np.zeros(M)
    for i, (sx, sy) in enumerate(source_data):
        src_profile = np.concatenate([np.mean(sx, 0), np.std(sx, 0)])
        dist = np.sqrt(np.sum((src_profile - target_profile) ** 2))
        simi_scores[i] = 1.0 / (1.0 + dist)

    # Step 2: Applicability scores (cross-source AUC)
    app_scores = np.zeros((M, M))
    for i in range(M):
        test_x, test_y = source_data[i]
        if len(set(test_y)) < 2:
            continue
        for j in range(M):
            if i == j:
                continue
            train_x, train_y = source_data[j]
            if len(set(train_y)) < 2:
                continue
            try:
                clf = LogisticRegression(max_iter=200, C=1.0,
                                        random_state=rng.randint(0, 100000))
                clf.fit(train_x, train_y)
                pred = clf.predict_proba(test_x)[:, 1]
                app_scores[i, j] = roc_auc_score(test_y, pred)
            except:
                app_scores[i, j] = 0.5

    # Step 3: Recommendation scores
    rec_scores = np.zeros(M)
    for i in range(M):
        for j in range(M):
            if j != i:
                rec_scores[i] += simi_scores[j] * app_scores[j, i]

    # Step 4: Select top-K and train
    if top_k is None:
        top_k = max(1, M // 2)
    top_idx = np.argsort(-rec_scores)[:top_k]

    train_x = np.vstack([source_data[i][0] for i in top_idx])
    train_y = np.concatenate([source_data[i][1] for i in top_idx])

    try:
        clf = LogisticRegression(max_iter=500, C=1.0,
                                 random_state=rng.randint(0, 100000))
        clf.fit(train_x, train_y)
        return clf.predict_proba(tX)[:, 1]
    except:
        return np.full(len(tX), 0.5)


# ============================================================
# eCPDP: Early Cross-Project Defect Prediction
# ============================================================
def run_ecpdp(source_data, tX, ty, rng):
    """eCPDP: Z-score + SVD alignment + feature selection + LR per source."""
    M = len(source_data)
    if M == 0:
        return np.full(len(tX), 0.5)

    prob_mat = np.zeros((len(tX), M))

    for i, (sx, sy) in enumerate(source_data):
        # Z-score normalize
        mu = np.mean(sx, 0)
        sigma = np.std(sx, 0)
        sigma[sigma == 0] = 1e-10
        sx_n = (sx - mu) / sigma
        tx_n = (tX - mu) / sigma

        # SVD alignment
        try:
            U, S, Vt = np.linalg.svd(sx_n.T, full_matrices=False)
            k = min(len(S), sx_n.shape[1])
            sx_aligned = (np.diag(S[:k]) @ Vt[:k]).T
            tx_aligned = (U[:, :k].T @ tx_n.T).T
        except:
            sx_aligned = sx_n
            tx_aligned = tx_n

        # Feature selection
        try:
            _, p_values = f_classif(sx_aligned, sy)
            p_values = np.nan_to_num(p_values, nan=1.0)
            sig_idx = np.where(p_values < 0.05)[0]
            if len(sig_idx) < 2:
                n_select = max(2, int(0.2 * sx_aligned.shape[1]))
                sig_idx = np.argsort(p_values)[:n_select]
            sx_sel = sx_aligned[:, sig_idx]
            tx_sel = tx_aligned[:, sig_idx]
        except:
            sx_sel = sx_aligned
            tx_sel = tx_aligned

        # Train LR per source
        try:
            clf = LogisticRegression(max_iter=500, C=1.0, class_weight='balanced',
                                     random_state=rng.randint(0, 100000))
            clf.fit(sx_sel, sy)
            prob_mat[:, i] = clf.predict_proba(tx_sel)[:, 1]
        except:
            prob_mat[:, i] = 0.5

    return prob_mat.mean(axis=1)


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--output-csv', default='results/more_baselines_results.csv')
    args = parser.parse_args()

    print("=" * 70)
    print(f"MORE BASELINES: CORAL, DeepCORAL, JMMD, CFPS, eCPDP ({args.repeats} reps)")
    print("=" * 70)

    all_proj = load_all(DATA_DIR)
    results = []

    for ds, names in GROUPS.items():
        avail = [n for n in names if n in all_proj]
        if len(avail) < 2:
            continue

        print(f"\n--- {ds} ({len(avail)} projects) ---")

        allX = np.vstack([all_proj[n][0] for n in avail])
        sc = MinMaxScaler().fit(allX)
        scaled = {n: (sc.transform(all_proj[n][0]), all_proj[n][1]) for n in avail}

        for target in avail:
            tX, ty = scaled[target]
            source_names = [n for n in avail if n != target]
            in_d = tX.shape[1]

            for rep in range(args.repeats):
                seed = rep * 42 + 7
                rng = np.random.RandomState(seed)

                # SMOTE-balanced sources
                bal_sources = []
                for sn in source_names:
                    bx, by = smote(scaled[sn][0], scaled[sn][1], rng)
                    bal_sources.append((bx, by))

                all_sX = np.vstack([b[0] for b in bal_sources])
                all_sy = np.concatenate([b[1] for b in bal_sources])

                methods = {
                    'CORAL': lambda: run_coral(all_sX, all_sy, tX, ty, rng),
                    'DeepCORAL': lambda: run_deep_coral(all_sX, all_sy, tX, ty, seed),
                    'JMMD': lambda: run_jmmd(all_sX, all_sy, tX, ty, seed),
                    'CFPS': lambda: run_cfps(bal_sources, tX, ty, rng),
                    'eCPDP': lambda: run_ecpdp(
                        [(scaled[sn][0], scaled[sn][1]) for sn in source_names],
                        tX, ty, rng),
                }

                for method_name, method_fn in methods.items():
                    t0 = time.time()
                    try:
                        proba = method_fn()
                    except Exception as e:
                        proba = np.full(len(tX), 0.5)

                    try:
                        auc = roc_auc_score(ty, proba)
                    except:
                        auc = 0.5
                    yhat = (proba >= 0.5).astype(int)
                    mcc = matthews_corrcoef(ty, yhat)
                    f1 = f1_score(ty, yhat, zero_division=0)
                    elapsed = time.time() - t0

                    results.append({
                        'dataset': ds, 'repeat': rep, 'method': method_name,
                        'target': target, 'auc': auc, 'mcc': mcc, 'f1': f1,
                        't_sec': elapsed
                    })

                if rep == 0:
                    last5 = results[-5:]
                    line = f"  {target:<22} "
                    for r in last5:
                        line += f"{r['method'][:5]}={r['auc']:.3f} "
                    print(line)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    by_method = defaultdict(lambda: {'auc': [], 'mcc': [], 'f1': []})
    for r in results:
        by_method[r['method']]['auc'].append(r['auc'])
        by_method[r['method']]['mcc'].append(r['mcc'])
        by_method[r['method']]['f1'].append(r['f1'])

    print(f"{'Method':<15} {'AUC':>8} {'MCC':>8} {'F1':>8}")
    print("-" * 40)
    for m in ['CORAL', 'DeepCORAL', 'JMMD', 'CFPS', 'eCPDP']:
        if m in by_method:
            d = by_method[m]
            print(f"{m:<15} {np.mean(d['auc']):>8.4f} {np.mean(d['mcc']):>8.4f} {np.mean(d['f1']):>8.4f}")

    # Save
    with open(args.output_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'repeat', 'method', 'target',
                                          'auc', 'mcc', 'f1', 't_sec'])
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f"\nSaved → {args.output_csv}")


if __name__ == "__main__":
    main()
