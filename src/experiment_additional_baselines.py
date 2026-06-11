"""Additional baselines: TCA+, TNB, Peters Filter (NNFilter).

These are classic CPDP methods used in both ASCSA and MASTER papers.
Runs 25 projects × leave-one-out × 30 reps.

Usage:
  python3 experiment_additional_baselines.py [--repeats 30]
"""
import sys, os, csv, time, warnings, argparse
warnings.filterwarnings("ignore")
import numpy as np
from collections import defaultdict
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score, matthews_corrcoef, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from scipy.spatial.distance import cdist

sys.path.insert(0, '.')
from experiment_moe import (load_all, smote, PAPER_PROJECT_GROUPS)

DATA_DIR = 'data/paper25'
GROUPS = PAPER_PROJECT_GROUPS


# ============================================================
# TCA+ (Transfer Component Analysis Plus)
# ============================================================
def tca_kernel(ker, X, X2=None, gamma=1.0):
    if ker == 'primal':
        return X
    elif ker == 'rbf':
        n1sq = np.sum(X ** 2, axis=0)
        n1 = X.shape[1]
        if X2 is None:
            D = (np.ones((n1, 1)) * n1sq).T + np.ones((n1, 1)) * n1sq - 2 * np.dot(X.T, X)
        else:
            n2sq = np.sum(X2 ** 2, axis=0)
            n2 = X2.shape[1]
            D = (np.ones((n2, 1)) * n1sq).T + np.ones((n1, 1)) * n2sq - 2 * np.dot(X.T, X2)
        return np.exp(-gamma * np.clip(D, 0, None))
    elif ker == 'linear':
        if X2 is None:
            return np.dot(X.T, X)
        return np.dot(X.T, X2)
    return X


def tca_transform(Xs, Xt, dim=30, lamb=1.0, gamma=1.0, kernel_type='primal'):
    """TCA: Transfer Component Analysis."""
    X = np.hstack((Xs.T, Xt.T))
    norms = np.linalg.norm(X, axis=0)
    norms[norms == 0] = 1e-10
    X = X / norms
    m, n = X.shape
    ns, nt = len(Xs), len(Xt)
    e = np.vstack((1.0 / ns * np.ones((ns, 1)), -1.0 / nt * np.ones((nt, 1))))
    M = e @ e.T
    M_norm = np.linalg.norm(M, 'fro')
    if M_norm > 0:
        M = M / M_norm
    H = np.eye(n) - 1.0 / n * np.ones((n, n))
    K = tca_kernel(kernel_type, X, None, gamma=gamma)
    n_eye = m if kernel_type == 'primal' else n
    a = K @ M @ K.T + lamb * np.eye(n_eye)
    b = K @ H @ K.T

    try:
        import scipy.linalg
        w, V = scipy.linalg.eig(a, b)
        ind = np.argsort(np.real(w))
        actual_dim = min(dim, len(ind))
        A = np.real(V[:, ind[:actual_dim]])
        Z = A.T @ K
        norms_z = np.linalg.norm(Z, axis=0)
        norms_z[norms_z == 0] = 1e-10
        Z = Z / norms_z
        return Z[:, :ns].T, Z[:, ns:].T
    except Exception:
        return Xs[:, :dim] if Xs.shape[1] >= dim else Xs, \
               Xt[:, :dim] if Xt.shape[1] >= dim else Xt


def tca_plus_select_norm(Xs, Xt):
    """TCA+ normalization selection based on distribution characteristics."""
    def dcv(X):
        n = min(len(X), 200)
        Xs = X[:n]
        D = cdist(Xs, Xs, 'euclidean')
        return np.mean(D), np.median(D), np.min(D[D > 0]) if np.any(D > 0) else 0, \
               np.max(D), np.std(D), len(X)

    def nominal(cs, ct):
        if cs == 0:
            return 'SAME'
        ratio = ct / cs
        if ratio < 0.4: return 'MUCH LESS'
        if ratio < 0.7: return 'LESS'
        if ratio < 0.9: return 'SLIGHTLY LESS'
        if ratio < 1.1: return 'SAME'
        if ratio < 1.3: return 'SLIGHTLY MORE'
        if ratio < 1.6: return 'MORE'
        return 'MUCH MORE'

    ds = dcv(Xs)
    dt = dcv(Xt)

    sim_mean = nominal(ds[0], dt[0])
    sim_std = nominal(ds[4], dt[4])
    sim_min = nominal(ds[2], dt[2])
    sim_max = nominal(ds[3], dt[3])
    sim_n = nominal(ds[5], dt[5])

    if sim_mean == 'SAME' and sim_std == 'SAME':
        return 'NoN'
    elif sim_n in ('MUCH MORE', 'MUCH LESS') and sim_min in ('MUCH MORE', 'MUCH LESS') \
            and sim_max in ('MUCH MORE', 'MUCH LESS'):
        return 'N1'
    elif (sim_std == 'MUCH MORE' and sim_n in ('SLIGHTLY LESS', 'LESS', 'MUCH LESS')) or \
         (sim_std == 'MUCH LESS' and sim_n in ('SLIGHTLY MORE', 'MORE', 'MUCH MORE')):
        return 'N3'
    elif (sim_std == 'MUCH MORE' and sim_n == 'MUCH MORE') or \
         (sim_std == 'MUCH LESS' and sim_n == 'MUCH LESS'):
        return 'N4'
    return 'N2'


def apply_norm(Xs, Xt, method):
    if method == 'NoN':
        return Xs.copy(), Xt.copy()
    elif method == 'N1':
        sc = MinMaxScaler()
        return sc.fit_transform(Xs), sc.fit_transform(Xt)
    elif method == 'N2':
        Xs_n = (Xs - np.mean(Xs, 0)) / (np.std(Xs, 0) + 1e-10)
        Xt_n = (Xt - np.mean(Xt, 0)) / (np.std(Xt, 0) + 1e-10)
        return Xs_n, Xt_n
    elif method == 'N3':
        ms, ss = np.mean(Xs, 0), np.std(Xs, 0) + 1e-10
        return (Xs - ms) / ss, (Xt - ms) / ss
    elif method == 'N4':
        mt, st = np.mean(Xt, 0), np.std(Xt, 0) + 1e-10
        return (Xs - mt) / st, (Xt - mt) / st
    return Xs, Xt


def run_tca_plus(sX, sy, tX, ty, rng):
    """Run TCA+ with automatic normalization selection."""
    norm_method = tca_plus_select_norm(sX, tX)
    sX_n, tX_n = apply_norm(sX, tX, norm_method)

    dim = min(30, sX_n.shape[1] - 1, len(sX_n) - 1, len(tX_n) - 1)
    if dim < 2:
        dim = 2

    try:
        sX_t, tX_t = tca_transform(sX_n, tX_n, dim=dim, lamb=1.0, gamma=1.0)
        sX_t = np.real(sX_t)
        tX_t = np.real(tX_t)
        sX_t = np.nan_to_num(sX_t, 0)
        tX_t = np.nan_to_num(tX_t, 0)
    except Exception:
        sX_t, tX_t = sX_n, tX_n

    clf = LogisticRegression(max_iter=500, C=1.0,
                             random_state=rng.randint(0, 100000))
    try:
        clf.fit(sX_t, sy)
        proba = clf.predict_proba(tX_t)[:, 1]
    except Exception:
        proba = np.full(len(tX), 0.5)

    return proba


# ============================================================
# TNB (Transfer Naive Bayes)
# ============================================================
def run_tnb(sX, sy, tX, ty):
    """TNB: data gravitation weighted Gaussian NB."""
    max_j = np.max(tX, 0)
    min_j = np.min(tX, 0)
    gra = np.zeros(len(sX))
    for i in range(len(sX)):
        count = 0
        for j in range(sX.shape[1]):
            if min_j[j] <= sX[i, j] <= max_j[j]:
                count += 1
        denom = sX.shape[1] - count + 1
        gra[i] = (count / denom) ** 2

    gra_sum = gra.sum()
    if gra_sum > 0:
        gra = gra / gra_sum
    else:
        gra = np.ones(len(sX)) / len(sX)

    clf = GaussianNB()
    clf.fit(sX, sy, sample_weight=gra)
    try:
        proba = clf.predict_proba(tX)[:, 1]
    except Exception:
        proba = np.full(len(tX), 0.5)
    return proba


# ============================================================
# Peters Filter (NNFilter)
# ============================================================
def run_peters(sX, sy, tX, ty, k=10):
    """Peters Filter: select k nearest source instances per target instance."""
    dist = cdist(tX, sX, 'euclidean')
    selected_idx = set()
    for i in range(len(tX)):
        nn_idx = np.argsort(dist[i])[:k]
        selected_idx.update(nn_idx)

    selected_idx = sorted(selected_idx)
    if len(selected_idx) < 5:
        selected_idx = list(range(len(sX)))

    fX = sX[selected_idx]
    fy = sy[selected_idx]

    clf = LogisticRegression(max_iter=500, C=1.0)
    try:
        if len(set(fy)) < 2:
            return np.full(len(tX), 0.5)
        clf.fit(fX, fy)
        proba = clf.predict_proba(tX)[:, 1]
    except Exception:
        proba = np.full(len(tX), 0.5)
    return proba


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--output-csv', default='results/additional_baselines_results.csv')
    args = parser.parse_args()

    print("=" * 70)
    print(f"ADDITIONAL BASELINES: TCA+, TNB, Peters Filter ({args.repeats} reps)")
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

            for rep in range(args.repeats):
                rng = np.random.RandomState(rep * 42 + 7)

                # Merge all sources + SMOTE
                balanced_sources = []
                for sn in source_names:
                    bx, by = smote(scaled[sn][0], scaled[sn][1], rng)
                    balanced_sources.append((bx, by))

                all_sX = np.vstack([b[0] for b in balanced_sources])
                all_sy = np.concatenate([b[1] for b in balanced_sources])

                for method_name, method_fn in [
                    ('TCA_plus', lambda sx, sy, tx, ty: run_tca_plus(sx, sy, tx, ty, rng)),
                    ('TNB', lambda sx, sy, tx, ty: run_tnb(sx, sy, tx, ty)),
                    ('PetersFilter', lambda sx, sy, tx, ty: run_peters(sx, sy, tx, ty)),
                ]:
                    t0 = time.time()
                    try:
                        proba = method_fn(all_sX, all_sy, tX, ty)
                    except Exception as e:
                        proba = np.full(len(tX), 0.5)

                    try:
                        auc = roc_auc_score(ty, proba)
                    except:
                        auc = 0.5
                    yhat = (proba >= 0.5).astype(int)
                    try:
                        mcc = matthews_corrcoef(ty, yhat)
                    except:
                        mcc = 0.0
                    try:
                        f1 = f1_score(ty, yhat, zero_division=0)
                    except:
                        f1 = 0.0

                    elapsed = time.time() - t0

                    results.append({
                        'dataset': ds, 'repeat': rep, 'method': method_name,
                        'target': target, 'auc': auc, 'mcc': mcc, 'f1': f1,
                        't_sec': elapsed
                    })

                if rep == 0:
                    last3 = results[-3:]
                    print(f"  {target:<22} "
                          f"TCA+={last3[0]['auc']:.4f} "
                          f"TNB={last3[1]['auc']:.4f} "
                          f"Peters={last3[2]['auc']:.4f}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY (mean over all targets and reps)")
    print("=" * 70)
    by_method = defaultdict(lambda: {'auc': [], 'mcc': [], 'f1': []})
    for r in results:
        by_method[r['method']]['auc'].append(r['auc'])
        by_method[r['method']]['mcc'].append(r['mcc'])
        by_method[r['method']]['f1'].append(r['f1'])

    print(f"{'Method':<15} {'AUC':>8} {'MCC':>8} {'F1':>8}")
    print("-" * 40)
    for m in sorted(by_method):
        d = by_method[m]
        print(f"{m:<15} {np.mean(d['auc']):>8.4f} {np.mean(d['mcc']):>8.4f} {np.mean(d['f1']):>8.4f}")

    # Per-target mean
    print(f"\n{'Target':<22} {'TCA+ AUC':>9} {'TNB AUC':>9} {'Peters AUC':>11}")
    print("-" * 53)
    all_targets = sorted(set(r['target'] for r in results))
    for target in all_targets:
        for m in ['TCA_plus', 'TNB', 'PetersFilter']:
            recs = [r for r in results if r['target'] == target and r['method'] == m]
            if recs:
                mean_auc = np.mean([r['auc'] for r in recs])
                if m == 'TCA_plus':
                    print(f"{target:<22} {mean_auc:>9.4f}", end='')
                elif m == 'TNB':
                    print(f" {mean_auc:>9.4f}", end='')
                else:
                    print(f" {mean_auc:>11.4f}")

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
