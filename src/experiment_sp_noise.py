"""SP-DiMoE Noise Source Injection Robustness (RQ6).

For each dataset family with 4+ projects, inject 1-2 cross-family "noise"
projects. Compare SP-DiMoE vs AllSourceNN performance before/after injection.
Reports DIS gating weights assigned to noise sources.

Noise types:
  label_shuffle — real features, randomly shuffled labels
  random_feat   — random Gaussian features, random labels

Usage:
  python3 experiment_sp_noise.py
"""
from __future__ import annotations
import csv, os, warnings
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score, matthews_corrcoef
from sklearn.linear_model import LogisticRegression
from collections import defaultdict
warnings.filterwarnings("ignore")
torch.set_num_threads(1)

PAPER_PROJECT_GROUPS = {
    "ReLink": ["apache", "safe", "zxing"],
    "AEEEM": ["equinox", "jdt", "lucene", "mylyn", "pde"],
    "JIRA": ["activemq-5.2.0", "derby-10.2.1.6", "groovy-1_5_7", "hbase-0.94.0",
             "hive-0.9.0", "jruby-1.1", "wicket-1.3.0.a-1"],
    "PROMISE": ["ant-1.3", "ivy-2.0", "jedit-4.1", "log4j-1.0", "synapse-1.2",
                "tomcat", "xalan-2.4"],
    "Kamei": ["bugzilla", "columba", "postgres"],
}

DATA_DIR = 'data/paper25'
N_REPS = 5


def load_csv_project(path):
    label_names = {"bug", "bugs", "defect", "defective", "label", "class", "is_defective"}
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


def dics_auc(src_X, tgt_X, rng, mx=200):
    n = min(len(src_X), len(tgt_X), mx)
    if n < 4: return 0.5
    si = rng.choice(len(src_X), n, replace=False)
    ti = rng.choice(len(tgt_X), n, replace=False)
    Xs, Xt = src_X[si], tgt_X[ti]
    vn = max(1, int(n*0.3))
    Xtr = np.vstack([Xs[vn:], Xt[vn:]])
    ytr = np.concatenate([np.zeros(n-vn), np.ones(n-vn)])
    Xv = np.vstack([Xs[:vn], Xt[:vn]])
    yv = np.concatenate([np.zeros(vn), np.ones(vn)])
    try:
        clf = LogisticRegression(max_iter=200, C=1.0, random_state=rng.randint(0,100000))
        clf.fit(Xtr, ytr)
        return roc_auc_score(yv, clf.predict_proba(Xv)[:,1])
    except: return 0.5


class SharedPrivateModel(nn.Module):
    def __init__(self, in_d, n_experts, hid=128, private_hid=64, dr=0.2):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_d, hid), nn.ReLU(), nn.Dropout(dr),
            nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(dr))
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hid, private_hid), nn.ReLU(), nn.Dropout(dr),
                nn.Linear(private_hid, 1))
            for _ in range(n_experts)])

    def forward_expert(self, x, idx):
        feat = self.shared(x)
        return torch.sigmoid(self.heads[idx](feat)).squeeze(-1)


def train_shared_private(model, clusters, weights, epochs=20, lr=1e-3, bs=64,
                         freeze_after=5):
    model.train()
    opt = optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCELoss(reduction='none')
    source_data = []
    for i, (cx, cy) in enumerate(clusters):
        Xt = torch.tensor(cx, dtype=torch.float32)
        yt = torch.tensor(cy, dtype=torch.float32)
        wt = torch.full((len(cx),), weights[i], dtype=torch.float32)
        source_data.append((Xt, yt, wt, i))
    for ep in range(epochs):
        if freeze_after > 0 and ep == freeze_after:
            for p in model.shared.parameters():
                p.requires_grad = False
            opt = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
        for Xt, yt, wt, idx in source_data:
            ds = TensorDataset(Xt, yt, wt)
            dl = DataLoader(ds, batch_size=bs, shuffle=True)
            for bX, by, bw in dl:
                opt.zero_grad()
                pred = model.forward_expert(bX, idx)
                loss = bce(pred, by)
                loss = (loss * bw).sum() / (bw.sum() + 1e-8)
                loss.backward()
                opt.step()


def make_noise_source(X_template, y_template, noise_type, rng):
    n, d = X_template.shape
    if noise_type == 'label_shuffle':
        X_noise = X_template.copy()
        y_noise = y_template.copy()
        rng.shuffle(y_noise)
    else:
        X_noise = rng.randn(n, d).astype(np.float32) * 0.5 + 0.5
        y_noise = rng.randint(0, 2, n).astype(np.int64)
    return X_noise, y_noise


def run_sp_dimoe(clusters, source_names, tX, in_d, rng, seed):
    """Run SP-DiMoE, return scores and per-source weights dict."""
    valid_idx = [i for i, (cx, cy) in enumerate(clusters) if len(cx) >= 8]
    valid = [clusters[i] for i in valid_idx]
    valid_names = [source_names[i] for i in valid_idx]
    if not valid:
        return np.full(len(tX), 0.5), {}

    torch.manual_seed(seed)
    weights = []
    source_ws = {}
    for i, (cx, cy) in enumerate(valid):
        au = dics_auc(cx, tX, rng)
        w = max(0.05, 1.0 - 2 * abs(au - 0.5))
        weights.append(w)
        source_ws[valid_names[i]] = w

    model = SharedPrivateModel(in_d, len(valid), hid=128, private_hid=64)
    train_shared_private(model, valid, weights, epochs=20, freeze_after=5)

    model.eval()
    tgt_T = torch.tensor(tX, dtype=torch.float32)
    preds, ws = [], []
    with torch.no_grad():
        for i in range(len(valid)):
            preds.append(model.forward_expert(tgt_T, i).numpy())
            ws.append(weights[i])
    ws_arr = np.array(ws, dtype=np.float32); ws_arr = ws_arr / ws_arr.sum()
    P = np.stack(preds, axis=0)
    return (P * ws_arr[:, None]).sum(axis=0), source_ws


def run_allsource_nn(clusters, tX, in_d, seed):
    """AllSource NN baseline (no gating, no MMD)."""
    valid = [(cx, cy) for cx, cy in clusters if len(cx) >= 8]
    if not valid:
        return np.full(len(tX), 0.5)
    all_sX = np.vstack([cx for cx, cy in valid])
    all_sy = np.concatenate([cy for cx, cy in valid])

    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(in_d, 128), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(128, 1), nn.Sigmoid())
    opt = optim.Adam(model.parameters(), lr=1e-3)
    bce = nn.BCELoss()
    loader = DataLoader(TensorDataset(
        torch.tensor(all_sX, dtype=torch.float32),
        torch.tensor(all_sy, dtype=torch.float32)), batch_size=64, shuffle=True)

    model.train()
    for ep in range(20):
        for bX, by in loader:
            opt.zero_grad()
            p = model(bX).squeeze(-1)
            loss = bce(p, by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        return model(torch.tensor(tX, dtype=torch.float32)).squeeze(-1).numpy()


def main():
    print("=" * 70)
    print("SP-DiMoE NOISE SOURCE INJECTION ROBUSTNESS (RQ6)")
    print("=" * 70)

    all_proj = load_all(DATA_DIR)
    results = []

    for ds, names in PAPER_PROJECT_GROUPS.items():
        avail = [n for n in names if n in all_proj]
        if len(avail) < 4:
            continue

        print(f"\n{'='*60}")
        print(f"{ds} ({len(avail)} projects)")
        print(f"{'='*60}")

        allX = np.vstack([all_proj[n][0] for n in avail])
        sc = MinMaxScaler().fit(allX)
        scaled = {n: (sc.transform(all_proj[n][0]), all_proj[n][1]) for n in avail}

        rng_base = np.random.RandomState(42)
        balanced_clean = {n: smote(X, y, rng_base) for n, (X, y) in scaled.items()}

        for target in avail:
            tX, ty = scaled[target]
            in_d = tX.shape[1]
            clean_sources = [n for n in avail if n != target]
            template_name = clean_sources[0]
            template_X, template_y = scaled[template_name]

            for noise_count in [0, 1, 2]:
                for noise_type in (['none'] if noise_count == 0 else ['label_shuffle', 'random_feat']):
                    balanced = dict(balanced_clean)
                    noise_names = []

                    if noise_count > 0:
                        for ni in range(noise_count):
                            nname = f"__noise_{noise_type}_{ni}"
                            noise_names.append(nname)
                            rng_n = np.random.RandomState(42 + ni * 100)
                            nX, ny = make_noise_source(template_X, template_y, noise_type, rng_n)
                            nX_s = sc.transform(nX) if noise_type == 'label_shuffle' else np.clip(nX, 0, 1)
                            balanced[nname] = smote(nX_s, ny, rng_n)

                    all_source_names = clean_sources + noise_names
                    all_clusters = [balanced[s] for s in all_source_names]
                    label = f"+{noise_count}{noise_type[:5]}" if noise_count > 0 else "clean"

                    sp_aucs, sp_mccs = [], []
                    allnn_aucs, allnn_mccs = [], []
                    noise_weights_all = defaultdict(list)

                    for rep in range(N_REPS):
                        seed = rep * 42 + 7
                        rng_rep = np.random.RandomState(seed)

                        scores_sp, ws_sp = run_sp_dimoe(
                            all_clusters, all_source_names, tX, in_d, rng_rep, seed)
                        try: sp_aucs.append(roc_auc_score(ty, scores_sp))
                        except: sp_aucs.append(0.5)
                        sp_mccs.append(matthews_corrcoef(ty, (scores_sp >= 0.5).astype(int)))
                        for ns in noise_names:
                            if ns in ws_sp:
                                noise_weights_all[ns].append(ws_sp[ns])

                        scores_nn = run_allsource_nn(all_clusters, tX, in_d, seed)
                        try: allnn_aucs.append(roc_auc_score(ty, scores_nn))
                        except: allnn_aucs.append(0.5)
                        allnn_mccs.append(matthews_corrcoef(ty, (scores_nn >= 0.5).astype(int)))

                    avg_noise_w = np.mean([np.mean(v) for v in noise_weights_all.values()]) if noise_weights_all else 0
                    noise_w_str = f" w_noise={avg_noise_w:.4f}" if noise_count > 0 else ""

                    result = {
                        'dataset': ds, 'target': target,
                        'noise_count': noise_count, 'noise_type': noise_type,
                        'sp_auc': np.mean(sp_aucs), 'sp_mcc': np.mean(sp_mccs),
                        'allnn_auc': np.mean(allnn_aucs), 'allnn_mcc': np.mean(allnn_mccs),
                        'avg_noise_weight': avg_noise_w
                    }
                    results.append(result)

                    print(f"  {target:<22} {label:<12} "
                          f"SP={np.mean(sp_aucs):.4f} "
                          f"AllNN={np.mean(allnn_aucs):.4f}"
                          f"{noise_w_str}", flush=True)

    # Summary
    print("\n" + "=" * 70)
    print("NOISE INJECTION SUMMARY")
    print("=" * 70)

    for noise_type in ['label_shuffle', 'random_feat']:
        print(f"\n--- Noise type: {noise_type} ---")
        for method_name, auc_key in [('SP-DiMoE', 'sp_auc'), ('AllSourceNN', 'allnn_auc')]:
            clean_recs = [r for r in results if r['noise_count'] == 0]
            baseline_auc = np.mean([r[auc_key] for r in clean_recs])
            print(f"  {method_name}:")
            print(f"    clean:    AUC={baseline_auc:.4f}")
            for nc in [1, 2]:
                recs = [r for r in results if r['noise_count'] == nc and r['noise_type'] == noise_type]
                if not recs: continue
                mean_auc = np.mean([r[auc_key] for r in recs])
                delta = mean_auc - baseline_auc
                print(f"    +{nc} noise: AUC={mean_auc:.4f} (Δ={delta:+.4f})")

    print(f"\nNoise source average gating weights (SP-DiMoE DIS gate):")
    for noise_type in ['label_shuffle', 'random_feat']:
        recs = [r for r in results if r['noise_count'] > 0 and r['noise_type'] == noise_type]
        if recs:
            avg_w = np.mean([r['avg_noise_weight'] for r in recs])
            print(f"  {noise_type:<20} avg_w = {avg_w:.4f}")

    # Save
    out_csv = 'results/sp_noise_results.csv'
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        fieldnames = ['dataset', 'target', 'noise_count', 'noise_type',
                     'sp_auc', 'sp_mcc', 'allnn_auc', 'allnn_mcc', 'avg_noise_weight']
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f"\nSaved → {out_csv}")


if __name__ == "__main__":
    main()
