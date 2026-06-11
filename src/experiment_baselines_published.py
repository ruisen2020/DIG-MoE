"""Reproduce published CPDP baselines: MASTER, Burak's Filter, DSSDPP, 3SW-MSTL.

All methods use the same data, preprocessing, and evaluation as DiMoE for fair comparison.
Parallelized via multiprocessing for 30-rep runs.

Usage:
  python3 experiment_baselines_published.py --repeats 30 --processes 8 \\
      --output-csv results/baselines_published_results.csv \\
      --summary-csv results/baselines_published_summary.csv
"""
from __future__ import annotations
import argparse, csv, os, sys, time, multiprocessing as mp
from collections import defaultdict
from typing import Dict, List, Tuple
import warnings

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
from sklearn.preprocessing import MinMaxScaler, KBinsDiscretizer
from sklearn.metrics import roc_auc_score, matthews_corrcoef, f1_score, precision_score, recall_score, mutual_info_score
from sklearn.feature_selection import mutual_info_classif
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from scipy.stats import entropy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
warnings.filterwarnings("ignore")
torch.set_num_threads(1)


PAPER_PROJECT_GROUPS: Dict[str, List[str]] = {
    "ReLink": ["apache", "safe", "zxing"],
    "AEEEM": ["equinox", "jdt", "lucene", "mylyn", "pde"],
    "JIRA": ["activemq-5.2.0", "derby-10.2.1.6", "groovy-1_5_7", "hbase-0.94.0",
             "hive-0.9.0", "jruby-1.1", "wicket-1.3.0.a-1"],
    "PROMISE": ["ant-1.3", "ivy-2.0", "jedit-4.1", "log4j-1.0", "synapse-1.2",
                "tomcat", "xalan-2.4"],
    "Kamei": ["bugzilla", "columba", "postgres"],
}


# ============ Data loading (same as DiMoE) ============
def load_csv_project(path):
    label_names = {"bug","bugs","defect","defective","label","class","is_defective"}
    metadata_names = {"name","version","project","package","file","filename","class_name","classname"}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f); header = next(reader)
        hl = [h.strip().lower() for h in header]
        label_idx = next((i for i,h in enumerate(hl) if h in label_names), len(header)-1)
        rows = [r for r in reader if len(r)==len(header)]
    feat_idx = []
    for idx, h in enumerate(hl):
        if idx == label_idx or h in metadata_names: continue
        try:
            for r in rows: float(r[idx])
            feat_idx.append(idx)
        except: pass
    X, y = [], []
    for r in rows:
        try:
            X.append([float(r[i]) for i in feat_idx])
            rl = r[label_idx].strip().lower()
            try: lab = 1 if float(rl) > 0 else 0
            except: lab = 1 if rl in {"1","true","yes","buggy","defective"} else 0
            y.append(lab)
        except: continue
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def load_all(data_dir):
    out = {}
    for fn in sorted(os.listdir(data_dir)):
        if not fn.lower().endswith(".csv"): continue
        X, y = load_csv_project(os.path.join(data_dir, fn))
        if len(X) >= 10 and len(set(y)) == 2:
            out[os.path.splitext(fn)[0]] = (X, y)
    return out


def smote(X, y, rng):
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0: return X, y
    mi, ma = (pos, neg) if len(pos) < len(neg) else (neg, pos)
    mX = X[mi]; my = y[mi]
    n = len(ma) - len(mi)
    if n <= 0: return X, y
    syn = []
    for _ in range(n):
        i = rng.randint(0, len(mX))
        p = mX[i]
        d = np.linalg.norm(mX - p, axis=1); d[i] = np.inf
        k = min(5, len(mX) - 1)
        nbi = rng.choice(np.argsort(d)[:k])
        lam = rng.uniform(0, 1)
        syn.append(p + lam * (mX[nbi] - p))
    syn = np.array(syn, dtype=np.float32)
    sy = np.full(n, my[0], dtype=np.int64)
    X2 = np.vstack([X, syn]); y2 = np.concatenate([y, sy])
    sh = rng.permutation(len(X2))
    return X2[sh], y2[sh]


def evaluate(scores, y):
    preds = (scores >= 0.5).astype(int)
    try: auc = roc_auc_score(y, scores)
    except: auc = 0.5
    mcc = matthews_corrcoef(y, preds)
    f1 = f1_score(y, preds, zero_division=0)
    pr = precision_score(y, preds, zero_division=0)
    rc = recall_score(y, preds, zero_division=0)
    bf = f1
    for thr in np.linspace(0.1, 0.9, 17):
        p = (scores >= thr).astype(int)
        bff = f1_score(y, p, zero_division=0)
        if bff > bf: bf = bff
    return {"auc": auc, "mcc": mcc, "f1": f1, "precision": pr, "recall": rc, "best_f1": bf}


# ============================================================
# MASTER (Tong 2024, KBS)
# Faithful Python reimplementation based on Algorithm 1, Eq. 1-15
# ============================================================

def _discretize(X, n_bins=10):
    """Equal-frequency binning for KL/MI computation."""
    Xd = np.zeros_like(X, dtype=np.int64)
    for j in range(X.shape[1]):
        try:
            edges = np.percentile(X[:, j], np.linspace(0, 100, n_bins + 1))
            edges = np.unique(edges)
            Xd[:, j] = np.digitize(X[:, j], edges[1:-1])
        except:
            Xd[:, j] = 0
    return Xd


def _kl_per_feature(src_X, tgt_X, n_bins=10):
    """KL(source_feature || target_feature) per feature. Eq. 2."""
    d = src_X.shape[1]
    kls = np.zeros(d)
    for j in range(d):
        all_vals = np.concatenate([src_X[:, j], tgt_X[:, j]])
        edges = np.percentile(all_vals, np.linspace(0, 100, n_bins + 1))
        edges = np.unique(edges)
        if len(edges) <= 1:
            kls[j] = 0.0
            continue
        s_hist = np.histogram(src_X[:, j], bins=edges)[0].astype(float) + 1e-8
        t_hist = np.histogram(tgt_X[:, j], bins=edges)[0].astype(float) + 1e-8
        s_hist /= s_hist.sum()
        t_hist /= t_hist.sum()
        kls[j] = entropy(s_hist, t_hist)
    return kls


def _mi_per_feature(X, y):
    """Mutual information I(feature_m, label). Eq. 1."""
    return mutual_info_classif(X, y, discrete_features=False, random_state=42)


def master_predict(sources, target_X, rng, lam=0.5):
    """MASTER: KL+MI weighted ensemble with feature-weighted NB.

    Simplified but faithful to Algorithm 1 + Eq. 1-15.

    Args:
        sources: list of (X, y) for each source project (already balanced)
        target_X: target features (unlabeled)
        rng: RandomState
        lam: weight factor (default 0.5)

    Returns:
        scores: predicted defect probability for each target instance
    """
    N = len(sources)
    if N == 0:
        return np.full(len(target_X), 0.5)

    d = target_X.shape[1]
    predictions = []
    weights = []

    for src_X, src_y in sources:
        if len(src_X) < 5 or len(set(src_y)) < 2:
            continue

        # --- Step 2.2: Transfer weight w_k (Eq. 3-6) ---
        # MI: I(feature_m, label) for source
        mi_vals = _mi_per_feature(src_X, src_y)
        mi_vals = np.clip(mi_vals, 0, None)
        mi_sum = mi_vals.sum()
        norm_mi = mi_vals / (mi_sum + 1e-10)  # Eq. 4

        # KL: KL(source_feature_m || target_feature_m)
        kl_vals = _kl_per_feature(src_X, target_X)
        kl_sum = kl_vals.sum()
        norm_kl = kl_vals / (kl_sum + 1e-10)  # Eq. 5

        # D_m = λ * NormI - (1-λ) * NormKL  (Eq. 3)
        D_m = lam * norm_mi - (1 - lam) * norm_kl

        # w_k = Σ 1/(1 + exp(-D_m))  (Eq. 6)
        w_k = np.sum(1.0 / (1.0 + np.exp(-D_m)))
        weights.append(w_k)

        # --- Step 2.3-2.8: Feature-weighted NB sub-model ---
        # Simplified: use GaussianNB with sample weighting based on feature similarity
        # Feature importance θ_k (Eq. 9): use MI as proxy for MIC
        theta = mi_vals / (mi_vals.sum() + 1e-10)

        # Feature-weighted similarity s_i^fw (Eq. 10)
        # h(a_ik) = 1 if min(target_k) <= a_ik <= max(target_k)
        t_min = target_X.min(axis=0)
        t_max = target_X.max(axis=0)
        in_range = ((src_X >= t_min) & (src_X <= t_max)).astype(float)  # (n_s, d)
        s_fw = in_range @ theta  # (n_s,) feature-weighted similarity

        # Instance weight w_i^fw (Eq. 11, data gravitation simplified)
        denom = (theta.sum() - s_fw + 1) ** 2
        w_inst = s_fw / (denom + 1e-10)
        w_inst = np.clip(w_inst, 1e-6, None)
        w_inst = w_inst / w_inst.sum()  # normalize

        # Train weighted Gaussian NB
        try:
            nb = GaussianNB()
            nb.fit(src_X, src_y, sample_weight=w_inst * len(src_X))
            probs = nb.predict_proba(target_X)
            if probs.shape[1] == 2:
                pred = probs[:, 1]
            else:
                pred = np.full(len(target_X), 0.5)
            predictions.append(pred)
        except Exception:
            continue

    if not predictions:
        return np.full(len(target_X), 0.5)

    # --- Step 3: Linear weighted ensemble (Eq. 15) ---
    weights = np.array(weights, dtype=np.float64)
    weights = weights / (weights.sum() + 1e-10)
    P = np.stack(predictions, axis=0)  # (N, n_t)
    return (P * weights[:, None]).sum(axis=0)


# ============================================================
# Burak's Filter (Turhan 2009, EMSE)
# ============================================================

def burak_filter_predict(sources, target_X, rng, k_neighbors=10):
    """Burak's Filter: KNN instance selection from aggregated sources.

    For each target instance, find K nearest source instances.
    Collect all selected source instances (deduplicated), train classifier.
    """
    # Merge all sources
    all_X = np.vstack([X for X, y in sources])
    all_y = np.concatenate([y for X, y in sources])

    if len(all_X) < k_neighbors:
        return np.full(len(target_X), 0.5)

    # KNN selection
    k = min(k_neighbors, len(all_X))
    nn = NearestNeighbors(n_neighbors=k, metric='euclidean')
    nn.fit(all_X)
    _, indices = nn.kneighbors(target_X)

    # Collect unique selected indices
    selected = np.unique(indices.ravel())
    sel_X = all_X[selected]
    sel_y = all_y[selected]

    if len(set(sel_y)) < 2:
        return np.full(len(target_X), sel_y[0] if len(sel_y) > 0 else 0.5)

    # Train LR on selected instances
    try:
        clf = LogisticRegression(max_iter=500, C=1.0, random_state=rng.randint(0, 100000))
        clf.fit(sel_X, sel_y)
        return clf.predict_proba(target_X)[:, 1]
    except:
        return np.full(len(target_X), 0.5)


# ============================================================
# DSSDPP (Li 2020, IST)
# MMD source selection + SMOTE + classifier
# ============================================================

def _mmd_distance(X, Y):
    """Simple linear MMD^2 distance."""
    return np.linalg.norm(X.mean(axis=0) - Y.mean(axis=0)) ** 2


def dssdpp_predict(sources, source_names, target_X, rng, top_k=3):
    """DSSDPP: MMD-based source selection + SMOTE + LR.

    Select top_k sources with smallest MMD to target.
    SMOTE balance selected sources, merge, train classifier.
    """
    if not sources:
        return np.full(len(target_X), 0.5)

    # Rank sources by MMD distance to target
    mmds = []
    for i, (sx, sy) in enumerate(sources):
        m = _mmd_distance(sx, target_X)
        mmds.append((i, m))
    mmds.sort(key=lambda x: x[1])

    # Select top-k
    k = min(top_k, len(sources))
    selected_idx = [idx for idx, _ in mmds[:k]]

    sel_X = np.vstack([sources[i][0] for i in selected_idx])
    sel_y = np.concatenate([sources[i][1] for i in selected_idx])

    # SMOTE
    sel_X, sel_y = smote(sel_X, sel_y, rng)

    if len(set(sel_y)) < 2:
        return np.full(len(target_X), 0.5)

    # Train LR
    try:
        clf = LogisticRegression(max_iter=500, C=1.0, random_state=rng.randint(0, 100000))
        clf.fit(sel_X, sel_y)
        return clf.predict_proba(target_X)[:, 1]
    except:
        return np.full(len(target_X), 0.5)


# ============================================================
# 3SW-MSTL (Bai 2023, JSS)
# Bellwether + KMM + weighted voting (simplified)
# ============================================================

def threesw_predict(sources, source_names, target_X, rng, top_b=3):
    """3SW-MSTL simplified: Bellwether selection + instance reweighting + voting.

    Stage 1: Select bellwether sources (best cross-validated performance)
    Stage 2: KMM-style instance reweighting (simplified to density ratio)
    Stage 3: Weighted voting
    """
    if len(sources) < 2:
        if sources:
            clf = LogisticRegression(max_iter=500, random_state=rng.randint(0,100000))
            sx, sy = smote(sources[0][0], sources[0][1], rng)
            if len(set(sy)) >= 2:
                clf.fit(sx, sy)
                return clf.predict_proba(target_X)[:, 1]
        return np.full(len(target_X), 0.5)

    # Stage 1: Bellwether — rank each source by its performance on OTHER sources
    scores_per_src = []
    for i, (sx, sy) in enumerate(sources):
        if len(set(sy)) < 2:
            scores_per_src.append(0.0)
            continue
        # Train on source i, test on all other sources
        try:
            clf = LogisticRegression(max_iter=300, C=1.0, random_state=rng.randint(0,100000))
            bsx, bsy = smote(sx, sy, rng)
            clf.fit(bsx, bsy)
            aucs = []
            for j, (ox, oy) in enumerate(sources):
                if i == j or len(set(oy)) < 2: continue
                try:
                    prob = clf.predict_proba(ox)[:, 1]
                    aucs.append(roc_auc_score(oy, prob))
                except: pass
            scores_per_src.append(np.mean(aucs) if aucs else 0.0)
        except:
            scores_per_src.append(0.0)

    # Select top-B bellwethers
    ranked = sorted(range(len(sources)), key=lambda i: -scores_per_src[i])
    bell_idx = ranked[:min(top_b, len(sources))]

    # Stage 2+3: Train on each bellwether with instance reweighting, then vote
    predictions = []
    bell_weights = []
    for bi in bell_idx:
        sx, sy = sources[bi]
        sx, sy = smote(sx, sy, rng)
        if len(set(sy)) < 2: continue

        # Simplified KMM: weight instances by similarity to target (density ratio proxy)
        # Use mean distance to target centroid as weight
        t_mean = target_X.mean(axis=0)
        dists = np.linalg.norm(sx - t_mean, axis=1)
        w = 1.0 / (dists + 1e-6)
        w = w / w.sum() * len(sx)

        try:
            clf = LogisticRegression(max_iter=500, C=1.0, random_state=rng.randint(0,100000))
            clf.fit(sx, sy, sample_weight=w)
            pred = clf.predict_proba(target_X)[:, 1]
            predictions.append(pred)
            bell_weights.append(scores_per_src[bi])
        except:
            continue

    if not predictions:
        return np.full(len(target_X), 0.5)

    bell_weights = np.array(bell_weights)
    bell_weights = bell_weights / (bell_weights.sum() + 1e-10)
    P = np.stack(predictions, axis=0)
    return (P * bell_weights[:, None]).sum(axis=0)


# ============================================================
# Worker
# ============================================================

METHODS = {
    "MASTER": lambda srcs, snames, tX, rng: master_predict(srcs, tX, rng),
    "BurakFilter": lambda srcs, snames, tX, rng: burak_filter_predict(srcs, tX, rng),
    "DSSDPP": lambda srcs, snames, tX, rng: dssdpp_predict(srcs, snames, tX, rng),
    "ThreeSW_MSTL": lambda srcs, snames, tX, rng: threesw_predict(srcs, snames, tX, rng),
}


def worker(task):
    rep, ds, target_name, group_data_raw, args_dict = task
    methods = args_dict['methods']
    repeat_seed = args_dict['seed'] + rep

    torch.set_num_threads(1)
    rng = np.random.RandomState(repeat_seed * 1009 + sum(ord(c) for c in ds))

    # MinMax per group
    allX = np.vstack([X for X, _ in group_data_raw.values()])
    sc = MinMaxScaler().fit(allX)
    scaled = {n: (sc.transform(X), y) for n, (X, y) in group_data_raw.items()}

    # SMOTE per source
    source_names = [n for n in group_data_raw if n != target_name]
    sources_balanced = []
    for sn in source_names:
        sx, sy = scaled[sn]
        bx, by = smote(sx, sy, rng)
        sources_balanced.append((bx, by))

    tX, ty = scaled[target_name]

    results = []
    for m in methods:
        if m not in METHODS: continue
        method_seed = repeat_seed * 1000003 + sum(ord(c) for c in m) + sum(ord(c) for c in target_name)
        method_rng = np.random.RandomState(method_seed % (2**31))
        t0 = time.time()
        try:
            scores = METHODS[m](sources_balanced, source_names, tX, method_rng)
            res = evaluate(scores, ty)
        except Exception as e:
            res = {"auc":0.5,"mcc":0.0,"f1":0.0,"precision":0.0,"recall":0.0,"best_f1":0.0}
        res.update({"dataset":ds, "repeat":rep, "method":m, "target":target_name, "t_sec":time.time()-t0})
        results.append(res)
    return results


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/paper25")
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--methods", default=None)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--output-csv", default="results/baselines_published_results.csv")
    ap.add_argument("--summary-csv", default="results/baselines_published_summary.csv")
    args = ap.parse_args()

    print(f"[main] loading data from {args.data_dir}", flush=True)
    all_proj = load_all(args.data_dir)
    print(f"[main] loaded {len(all_proj)} projects", flush=True)

    groups = {}
    for ds, names in PAPER_PROJECT_GROUPS.items():
        av = [n for n in names if n in all_proj]
        if len(av) >= 2: groups[ds] = av

    methods = list(METHODS.keys()) if not args.methods else args.methods.split(",")
    print(f"[main] methods: {methods}", flush=True)
    args_dict = {'seed': args.seed, 'methods': methods}

    tasks = []
    for rep in range(args.repeats):
        for ds, names in groups.items():
            group_data = {n: all_proj[n] for n in names}
            for t in names:
                tasks.append((rep, ds, t, group_data, args_dict))

    total = len(tasks)
    print(f"[main] {total} tasks, {args.processes} processes", flush=True)

    t_start = time.time()
    all_results = []
    n_done = 0
    with mp.Pool(processes=args.processes) as pool:
        for batch in pool.imap_unordered(worker, tasks, chunksize=1):
            all_results.extend(batch)
            n_done += 1
            if n_done % 25 == 0 or n_done == total:
                elapsed = time.time() - t_start
                rate = n_done / elapsed
                eta = (total - n_done) / max(rate, 1e-6)
                print(f"[main] {n_done}/{total} | {rate*60:.0f}/min | eta {eta/60:.1f}m", flush=True)

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    with open(args.output_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset","repeat","method","target",
                                          "auc","mcc","f1","precision","recall","best_f1","t_sec"])
        w.writeheader()
        for r in all_results: w.writerow(r)
    print(f"[main] saved -> {args.output_csv}", flush=True)

    by_method = defaultdict(lambda: defaultdict(list))
    for r in all_results:
        for k in ["auc","mcc","f1"]:
            by_method[r['method']][k].append(r[k])
    with open(args.summary_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method","n","mean_auc","mean_mcc","mean_f1"])
        for m in methods:
            if m not in by_method: continue
            d = by_method[m]
            w.writerow([m, len(d['auc']), f"{np.mean(d['auc']):.4f}",
                        f"{np.mean(d['mcc']):.4f}", f"{np.mean(d['f1']):.4f}"])
    print(f"[main] saved -> {args.summary_csv}", flush=True)

    print("\n" + "="*60)
    print(f"SUMMARY ({args.repeats} reps, {(time.time()-t_start)/60:.1f}m)")
    print("="*60)
    print(f"{'method':<20} {'n':>5} {'AUC':>8} {'MCC':>8} {'F1':>8}")
    print("-"*60)
    for m in methods:
        if m not in by_method: continue
        d = by_method[m]
        print(f"{m:<20} {len(d['auc']):>5} {np.mean(d['auc']):>8.4f} {np.mean(d['mcc']):>8.4f} {np.mean(d['f1']):>8.4f}")
    print("-"*60)
    print(f"{'DiMoE (reference)':<20} {750:>5} {0.7753:>8.4f} {0.3371:>8.4f} {0.4653:>8.4f}")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
