"""MoE variants for CPDP — first empirical pass.

Builds 4 minimal MoE variants on top of existing infrastructure (spectral clustering,
DICS scoring, MMD) to test whether soft selection / per-expert ensemble actually
beats hard Top-K (DDSelect_MMD = 0.7447) and no-selection (AllSourceMMD = 0.7518).

Variants:
  V1 = MoE_SoftReweight     : 1 model on all sources, sample-weighted by 1/DS
                              + MMD on weighted source vs target
  V2 = MoE_ExpertAvg        : K experts (one per cluster), uniform average at inference
  V3 = MoE_ExpertDICS       : K experts, DICS-weighted average at inference
  V4 = MoE_ExpertGate       : K experts, per-sample cosine gating (centroid similarity)

All variants use:
  - Same spectral clustering as existing pipeline
  - Same DefectDNN architecture (2x128 ReLU dropout 0.2)
  - Same SMOTE / MinMax / MMD setup
  - Same 25 projects, 5 families, leave-one-out

Usage:
  python3 experiment_moe.py --repeats 10 --output-csv results/moe_v1_results.csv \\
                            --summary-csv results/moe_v1_summary.csv
"""
from __future__ import annotations
import argparse, csv, os, sys, time
from collections import defaultdict
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score, matthews_corrcoef, f1_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression

# ============================================================
# Reuse from experiment_pytorch.py — copy minimal needed functions
# ============================================================

PAPER_PROJECT_GROUPS: Dict[str, List[str]] = {
    "ReLink": ["apache", "safe", "zxing"],
    "AEEEM": ["equinox", "jdt", "lucene", "mylyn", "pde"],
    "JIRA": ["activemq-5.2.0", "derby-10.2.1.6", "groovy-1_5_7", "hbase-0.94.0",
             "hive-0.9.0", "jruby-1.1", "wicket-1.3.0.a-1"],
    "PROMISE": ["ant-1.3", "ivy-2.0", "jedit-4.1", "log4j-1.0", "synapse-1.2",
                "tomcat", "xalan-2.4"],
    "Kamei": ["bugzilla", "columba", "postgres"],
}


def load_csv_project(path: str) -> Tuple[np.ndarray, np.ndarray]:
    label_names = {"bug", "bugs", "defect", "defective", "label", "class", "is_defective"}
    metadata_names = {"name", "version", "project", "package", "file", "filename", "class_name", "classname"}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f); header = next(reader)
        hl = [h.strip().lower() for h in header]
        label_idx = next((i for i, h in enumerate(hl) if h in label_names), len(header) - 1)
        rows = [r for r in reader if len(r) == len(header)]
    feat_idx = []
    for idx, h in enumerate(hl):
        if idx == label_idx or h in metadata_names: continue
        try:
            for r in rows: float(r[idx])
            feat_idx.append(idx)
        except (ValueError, TypeError): pass
    X, y = [], []
    for r in rows:
        try:
            X.append([float(r[i]) for i in feat_idx])
            rl = r[label_idx].strip().lower()
            try: lab = 1 if float(rl) > 0 else 0
            except ValueError: lab = 1 if rl in {"1","true","yes","buggy","defective"} else 0
            y.append(lab)
        except (ValueError, TypeError): continue
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def load_all(data_dir: str):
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
        nb = mX[nbi]
        lam = rng.uniform(0, 1)
        syn.append(p + lam * (nb - p))
    syn = np.array(syn, dtype=np.float32)
    sy = np.full(n, my[0], dtype=np.int64)
    X2 = np.vstack([X, syn]); y2 = np.concatenate([y, sy])
    sh = rng.permutation(len(X2))
    return X2[sh], y2[sh]


def adaptive_spectral(X, max_c=5, rng=None):
    n = len(X)
    if n < 8: return np.zeros(n, dtype=int)
    nn_ = max(2, int(np.ceil(np.log(n))))
    upper = min(max_c, n - 1)
    best_k = 2
    try:
        from sklearn.neighbors import kneighbors_graph
        from scipy.sparse.linalg import eigsh
        from scipy.sparse import diags, eye
        aff = kneighbors_graph(X, n_neighbors=nn_, mode='connectivity', include_self=False)
        aff = 0.5 * (aff + aff.T)
        deg = np.array(aff.sum(axis=1)).flatten(); deg[deg == 0] = 1e-10
        Di = diags(1.0 / np.sqrt(deg))
        L = eye(n) - Di @ aff @ Di
        n_eig = min(upper + 1, n - 1)
        ev, _ = eigsh(L.tocsc(), k=n_eig, which='SM')
        ev = np.sort(np.real(ev))
        gaps = [ev[i+1] - ev[i] for i in range(1, min(upper, len(ev)-1))]
        if gaps: best_k = int(np.argmax(gaps)) + 2
    except Exception: best_k = min(3, upper)
    best_k = max(2, min(best_k, upper))
    try:
        sc = SpectralClustering(n_clusters=best_k, affinity='nearest_neighbors',
                                n_neighbors=nn_, random_state=rng.randint(0, 100000))
        return sc.fit_predict(X)
    except Exception:
        return np.zeros(n, dtype=int)


def dics_auc(src_X, tgt_X, rng, mx=200):
    n = min(len(src_X), len(tgt_X), mx)
    if n < 4: return 0.5
    si = rng.choice(len(src_X), n, replace=False)
    ti = rng.choice(len(tgt_X), n, replace=False)
    Xs = src_X[si]; Xt = tgt_X[ti]
    vn = max(1, int(n * 0.3))
    Xtr = np.vstack([Xs[vn:], Xt[vn:]])
    ytr = np.concatenate([np.zeros(n-vn), np.ones(n-vn)])
    Xv = np.vstack([Xs[:vn], Xt[:vn]])
    yv = np.concatenate([np.zeros(vn), np.ones(vn)])
    try:
        clf = LogisticRegression(max_iter=200, C=1.0, random_state=rng.randint(0,100000))
        clf.fit(Xtr, ytr)
        return roc_auc_score(yv, clf.predict_proba(Xv)[:, 1])
    except Exception:
        return 0.5


# ============================================================
# Models
# ============================================================

class DefectDNN(nn.Module):
    def __init__(self, in_d, hid=128, dr=0.2):
        super().__init__()
        self.fe = nn.Sequential(
            nn.Linear(in_d, hid), nn.ReLU(), nn.Dropout(dr),
            nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(dr))
        self.cls = nn.Linear(hid, 1)
    def forward(self, x): return torch.sigmoid(self.cls(self.fe(x))).squeeze(-1)
    def features(self, x): return self.fe(x)


def rbf_k(X, Y, g=1.0):
    Xs = (X**2).sum(1, keepdim=True); Ys = (Y**2).sum(1, keepdim=True)
    d = Xs + Ys.T - 2 * X @ Y.T
    return torch.exp(-g * d.clamp(min=0.0))


def mmd_loss(sf, tf, g=1.0):
    if sf.size(0) == 0 or tf.size(0) == 0: return torch.tensor(0.0)
    return rbf_k(sf, sf, g).mean() + rbf_k(tf, tf, g).mean() - 2.0 * rbf_k(sf, tf, g).mean()


def train_dnn_mmd_weighted(model, X, y, tgt_X, w=None, epochs=20, lr=1e-3, bs=64,
                           mmd_lam=0.5, device='cpu'):
    """Train DefectDNN with optional per-sample weights w (numpy) and MMD."""
    model = model.to(device); model.train()
    opt = optim.Adam(model.parameters(), lr=lr)
    # weighted BCE: use sample_weight via reduction='none' then mean(w*loss)
    bce = nn.BCELoss(reduction='none')
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    if w is None: w = np.ones(len(X), dtype=np.float32)
    wt = torch.tensor(w, dtype=torch.float32)
    ds = TensorDataset(Xt, yt, wt)
    dl = DataLoader(ds, batch_size=bs, shuffle=True)
    tgt_T = torch.tensor(tgt_X, dtype=torch.float32).to(device)
    for ep in range(epochs):
        for bX, by, bw in dl:
            bX, by, bw = bX.to(device), by.to(device), bw.to(device)
            opt.zero_grad()
            p = model(bX)
            ls = bce(p, by)
            cls_l = (ls * bw).sum() / (bw.sum() + 1e-8)
            if mmd_lam > 0 and len(tgt_T) > 0:
                sf = model.features(bX)
                ti = torch.randperm(len(tgt_T))[:bs]
                tf = model.features(tgt_T[ti])
                g = 1.0 / sf.size(1)
                cls_l = cls_l + mmd_lam * mmd_loss(sf, tf, g)
            cls_l.backward(); opt.step()


def evaluate(scores, y):
    preds = (scores >= 0.5).astype(int)
    try: auc = roc_auc_score(y, scores)
    except ValueError: auc = 0.5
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
# MoE Variants
# ============================================================

def moe_v1_soft_reweight(clusters, target_X, input_dim, rng, mmd_lam, epochs, device):
    """V1: 1 model on all sources, sample weights = inverse DICS score."""
    # Score each cluster
    ws = []
    for cx, cy in clusters:
        if len(cx) < 4: au = 0.5
        else: au = dics_auc(cx, target_X, rng)
        ds_score = 2 * abs(au - 0.5)
        # weight = 1 - ds (higher when indistinguishable)
        w = max(0.05, 1.0 - ds_score)
        ws.append(w)
    # Build training set with per-sample weight
    Xs, ys, sample_w = [], [], []
    for (cx, cy), w in zip(clusters, ws):
        Xs.append(cx); ys.append(cy)
        sample_w.append(np.full(len(cx), w, dtype=np.float32))
    X = np.vstack(Xs); y = np.concatenate(ys); sw = np.concatenate(sample_w)
    model = DefectDNN(input_dim)
    train_dnn_mmd_weighted(model, X, y, target_X, w=sw,
                            epochs=epochs, mmd_lam=mmd_lam, device=device)
    model.eval()
    with torch.no_grad():
        sc = model(torch.tensor(target_X, dtype=torch.float32).to(device)).cpu().numpy()
    return sc


def moe_v2_expert_avg(clusters, target_X, input_dim, rng, mmd_lam, epochs, device):
    """V2: One expert per cluster, uniform average."""
    preds = []
    for cx, cy in clusters:
        if len(cx) < 8: continue
        model = DefectDNN(input_dim)
        train_dnn_mmd_weighted(model, cx, cy, target_X, w=None,
                                epochs=epochs, mmd_lam=mmd_lam, device=device)
        model.eval()
        with torch.no_grad():
            p = model(torch.tensor(target_X, dtype=torch.float32).to(device)).cpu().numpy()
        preds.append(p)
    if not preds:
        return np.zeros(len(target_X), dtype=np.float32) + 0.5
    return np.mean(preds, axis=0)


def moe_v3_expert_dics(clusters, target_X, input_dim, rng, mmd_lam, epochs, device):
    """V3: One expert per cluster, weighted by inverse DICS score."""
    preds, ws = [], []
    for cx, cy in clusters:
        if len(cx) < 8: continue
        au = dics_auc(cx, target_X, rng)
        ds_score = 2 * abs(au - 0.5)
        w = max(0.05, 1.0 - ds_score)
        model = DefectDNN(input_dim)
        train_dnn_mmd_weighted(model, cx, cy, target_X, w=None,
                                epochs=epochs, mmd_lam=mmd_lam, device=device)
        model.eval()
        with torch.no_grad():
            p = model(torch.tensor(target_X, dtype=torch.float32).to(device)).cpu().numpy()
        preds.append(p); ws.append(w)
    if not preds:
        return np.zeros(len(target_X), dtype=np.float32) + 0.5
    ws = np.array(ws, dtype=np.float32); ws = ws / ws.sum()
    P = np.stack(preds, axis=0)  # (K, n)
    return (P * ws[:, None]).sum(axis=0)


def moe_v4_expert_gate(clusters, target_X, input_dim, rng, mmd_lam, epochs, device):
    """V4: One expert per cluster, per-sample gating via cosine sim to cluster centroid."""
    preds, centroids = [], []
    for cx, cy in clusters:
        if len(cx) < 8: continue
        model = DefectDNN(input_dim)
        train_dnn_mmd_weighted(model, cx, cy, target_X, w=None,
                                epochs=epochs, mmd_lam=mmd_lam, device=device)
        model.eval()
        with torch.no_grad():
            p = model(torch.tensor(target_X, dtype=torch.float32).to(device)).cpu().numpy()
        preds.append(p)
        centroids.append(cx.mean(axis=0))
    if not preds:
        return np.zeros(len(target_X), dtype=np.float32) + 0.5
    centroids = np.stack(centroids, axis=0)  # (K, d)
    # cosine similarity per target sample to each centroid
    tn = target_X / (np.linalg.norm(target_X, axis=1, keepdims=True) + 1e-8)
    cn = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8)
    sims = tn @ cn.T  # (n, K)
    # softmax over K
    sims = sims - sims.max(axis=1, keepdims=True)
    w = np.exp(sims * 5.0)  # temp = 0.2 (sharper)
    w = w / (w.sum(axis=1, keepdims=True) + 1e-8)  # (n, K)
    P = np.stack(preds, axis=0).T  # (n, K)
    return (P * w).sum(axis=1)


METHODS = {
    "MoE_V1_SoftReweight": moe_v1_soft_reweight,
    "MoE_V2_ExpertAvg":    moe_v2_expert_avg,
    "MoE_V3_ExpertDICS":   moe_v3_expert_dics,
    "MoE_V4_ExpertGate":   moe_v4_expert_gate,
}


# ============================================================
# Main loop
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/paper25")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mmd-lambda", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--cluster-by", choices=["spectral", "project"], default="project",
                    help="How to form 'clusters' for MoE: per-project (simple) or spectral subclusters within each project")
    ap.add_argument("--methods", default=None, help="comma-separated subset of MoE variants")
    ap.add_argument("--output-csv", default="results/moe_results.csv")
    ap.add_argument("--summary-csv", default="results/moe_summary.csv")
    args = ap.parse_args()

    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device: {device}", flush=True)
    all_proj = load_all(args.data_dir)
    print(f"loaded {len(all_proj)} projects", flush=True)

    groups = {}
    for ds, names in PAPER_PROJECT_GROUPS.items():
        av = [n for n in names if n in all_proj]
        if len(av) >= 2: groups[ds] = av
    for ds, ns in groups.items():
        print(f"  {ds}: {len(ns)} projects -> {ns}", flush=True)

    methods = list(METHODS.keys()) if not args.methods else args.methods.split(",")
    print(f"methods: {methods}", flush=True)

    rows = []
    header = "Dataset\tRepeat\tMethod\tTarget\tAUC\tMCC\tF1\tPrec\tRec\tBestF1\tT(s)"
    print(header, flush=True)

    t_start = time.time()
    for rep in range(args.repeats):
        rep_seed = args.seed + rep
        for ds, names in groups.items():
            rng = np.random.RandomState(rep_seed * 1009 + sum(ord(c) for c in ds))
            torch.manual_seed(rep_seed * 1009 + sum(ord(c) for c in ds))

            # Per-group MinMax (fit on union)
            allX = np.vstack([all_proj[n][0] for n in names])
            sc = MinMaxScaler().fit(allX)
            scaled = {n: (sc.transform(all_proj[n][0]), all_proj[n][1]) for n in names}

            # SMOTE per project (source side)
            balanced = {n: smote(X, y, rng) for n, (X, y) in scaled.items()}

            # Cluster map: spectral within each project, OR use whole project as one cluster
            cluster_map = {}
            for n, (bX, by) in balanced.items():
                if args.cluster_by == "spectral":
                    labels = adaptive_spectral(bX, max_c=5, rng=rng)
                    cs = []
                    for lb in sorted(set(labels)):
                        mask = labels == lb
                        if mask.sum() >= 3:
                            cs.append((bX[mask], by[mask]))
                    if not cs: cs = [(bX, by)]
                    cluster_map[n] = cs
                else:
                    cluster_map[n] = [(bX, by)]

            for ti, tn in enumerate(names):
                tX, ty = scaled[tn]
                sn = [n for n in names if n != tn]
                in_d = tX.shape[1]
                all_clusters = []
                for s in sn:
                    all_clusters.extend(cluster_map[s])

                for m in methods:
                    if m not in METHODS:
                        print(f"  unknown method {m}, skip", flush=True); continue
                    method_seed = rep_seed * 1000003 + ti * 9176 + sum(ord(c) for c in m)
                    torch.manual_seed(method_seed)
                    np.random.seed(method_seed % (2**31))
                    method_rng = np.random.RandomState(method_seed % (2**31))
                    t0 = time.time()
                    try:
                        scores = METHODS[m](all_clusters, tX, in_d, method_rng,
                                            args.mmd_lambda, args.epochs, device)
                    except Exception as e:
                        print(f"  [{ds}/{tn}/{m}] FAILED: {e}", flush=True)
                        continue
                    res = evaluate(scores, ty)
                    res["dataset"] = ds; res["repeat"] = rep; res["method"] = m
                    res["target"] = tn; res["t_sec"] = time.time() - t0
                    rows.append(res)
                    print(f"{ds}\t{rep}\t{m}\t{tn}\t{res['auc']:.4f}\t{res['mcc']:.4f}\t"
                          f"{res['f1']:.4f}\t{res['precision']:.4f}\t{res['recall']:.4f}\t"
                          f"{res['best_f1']:.4f}\t{res['t_sec']:.1f}", flush=True)

    # Save CSV
    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    with open(args.output_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset","repeat","method","target",
                                          "auc","mcc","f1","precision","recall","best_f1","t_sec"])
        w.writeheader()
        for r in rows: w.writerow(r)
    print(f"saved per-run -> {args.output_csv}", flush=True)

    # Summary
    by_method = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k in ["auc","mcc","f1","precision","recall","best_f1"]:
            by_method[r["method"]][k].append(r[k])
    with open(args.summary_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method","n","mean_auc","mean_mcc","mean_f1","mean_precision","mean_recall","mean_best_f1"])
        for m in methods:
            if m not in by_method: continue
            d = by_method[m]; n = len(d["auc"])
            w.writerow([m, n, f"{np.mean(d['auc']):.4f}", f"{np.mean(d['mcc']):.4f}",
                        f"{np.mean(d['f1']):.4f}", f"{np.mean(d['precision']):.4f}",
                        f"{np.mean(d['recall']):.4f}", f"{np.mean(d['best_f1']):.4f}"])
    print(f"saved summary -> {args.summary_csv}", flush=True)

    # Print comparison vs known baselines
    print("\n" + "="*72)
    print("SUMMARY (this run)")
    print("="*72)
    print(f"{'method':<24} {'n':>5} {'AUC':>8} {'MCC':>8} {'F1':>8} {'BestF1':>8}")
    print("-"*72)
    for m in methods:
        if m not in by_method: continue
        d = by_method[m]; n = len(d["auc"])
        print(f"{m:<24} {n:>5} {np.mean(d['auc']):>8.4f} {np.mean(d['mcc']):>8.4f} "
              f"{np.mean(d['f1']):>8.4f} {np.mean(d['best_f1']):>8.4f}")
    print("-"*72)
    print(f"{'BASELINES (30-rep)':<24}")
    print(f"{'AllSourceMMD':<24} {750:>5} {0.7518:>8.4f} {0.3060:>8.4f} {0.4473:>8.4f} {0.5173:>8.4f}")
    print(f"{'AllSourceNN':<24} {750:>5} {0.7435:>8.4f} {0.3095:>8.4f} {0.4287:>8.4f} {0.5089:>8.4f}")
    print(f"{'DDSelect_MMD':<24} {750:>5} {0.7447:>8.4f} {0.2892:>8.4f} {0.4336:>8.4f} {0.4982:>8.4f}")
    print(f"{'DDSelect_DANN':<24} {750:>5} {0.7393:>8.4f} {0.2786:>8.4f} {0.4281:>8.4f} {0.4920:>8.4f}")
    print(f"{'ASCSA':<24} {750:>5} {0.7381:>8.4f} {0.2825:>8.4f} {0.4274:>8.4f} {0.4947:>8.4f}")
    print(f"\nTotal time: {(time.time()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
