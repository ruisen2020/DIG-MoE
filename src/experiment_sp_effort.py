"""SP-DiMoE Effort-Aware Evaluation: P_opt@20%, IFA, Recall@20%LOC.

Runs SP-DiMoE and key baselines for 1 rep, collects per-instance scores,
then computes effort-aware metrics using LOC from the original CSVs.

Usage:
  python3 experiment_sp_effort.py
"""
import csv, os, warnings
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from collections import defaultdict
warnings.filterwarnings("ignore")
torch.set_num_threads(1)

DATA_DIR = 'data/paper25'

GROUPS = {
    "ReLink": ["apache", "safe", "zxing"],
    "AEEEM": ["equinox", "jdt", "lucene", "mylyn", "pde"],
    "JIRA": ["activemq-5.2.0", "derby-10.2.1.6", "groovy-1_5_7", "hbase-0.94.0",
             "hive-0.9.0", "jruby-1.1", "wicket-1.3.0.a-1"],
    "PROMISE": ["ant-1.3", "ivy-2.0", "jedit-4.1", "log4j-1.0", "synapse-1.2",
                "tomcat", "xalan-2.4"],
    "Kamei": ["bugzilla", "columba", "postgres"],
}

LOC_COLS = {
    'ReLink': 'CountLine', 'AEEEM': 'CountLine',
    'JIRA': 'CountLine', 'PROMISE': 'loc', 'Kamei': 'lt',
}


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


def get_family(target):
    for fam, names in GROUPS.items():
        if target in names:
            return fam
    return None


def load_loc(target):
    fam = get_family(target)
    if fam is None: return None
    loc_col = LOC_COLS[fam]
    path = os.path.join(DATA_DIR, f'{target}.csv')
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        actual_col = None
        for h in header:
            if h.lower().strip() == loc_col.lower():
                actual_col = h; break
        if actual_col is None:
            for h in header:
                if 'countline' in h.lower() or h.lower() == 'loc' or h.lower() == 'lt':
                    actual_col = h; break
        if actual_col is None:
            return None
        locs = []
        for row in reader:
            try: locs.append(max(1, int(float(row[actual_col]))))
            except: locs.append(1)
    return np.array(locs)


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


def popt_at_k(y_true, scores, loc, k=0.2):
    n = len(y_true)
    total_loc = loc.sum()
    total_defects = y_true.sum()
    if total_defects == 0 or total_loc == 0:
        return np.nan

    order = np.argsort(-scores)
    cum_loc = np.cumsum(loc[order]) / total_loc
    cum_def = np.cumsum(y_true[order]) / total_defects
    idx = min(np.searchsorted(cum_loc, k), n - 1)
    recall_model = cum_def[idx]

    density = y_true / np.maximum(loc, 1)
    opt_order = np.argsort(-density)
    opt_cum_loc = np.cumsum(loc[opt_order]) / total_loc
    opt_cum_def = np.cumsum(y_true[opt_order]) / total_defects
    idx_opt = min(np.searchsorted(opt_cum_loc, k), n - 1)
    recall_optimal = opt_cum_def[idx_opt]

    worst_order = np.argsort(density)
    worst_cum_loc = np.cumsum(loc[worst_order]) / total_loc
    worst_cum_def = np.cumsum(y_true[worst_order]) / total_defects
    idx_worst = min(np.searchsorted(worst_cum_loc, k), n - 1)
    recall_worst = worst_cum_def[idx_worst]

    denom = recall_optimal - recall_worst
    if denom == 0: return 1.0
    return 1.0 - (recall_optimal - recall_model) / denom


def ifa(y_true, scores):
    order = np.argsort(-scores)
    for i, idx in enumerate(order):
        if y_true[idx] == 1:
            return i
    return len(y_true)


def recall_at_k_loc(y_true, scores, loc, k=0.2):
    total_loc = loc.sum()
    total_defects = y_true.sum()
    if total_defects == 0: return np.nan
    order = np.argsort(-scores)
    cum_loc = np.cumsum(loc[order]) / total_loc
    cum_def = np.cumsum(y_true[order]) / total_defects
    idx = min(np.searchsorted(cum_loc, k), len(y_true) - 1)
    return cum_def[idx]


def run_sp_dimoe(clusters, tX, in_d, rng):
    valid = [(cx, cy) for cx, cy in clusters if len(cx) >= 8]
    if not valid:
        return np.full(len(tX), 0.5)

    weights = []
    for cx, cy in valid:
        au = dics_auc(cx, tX, rng)
        weights.append(max(0.05, 1.0 - 2 * abs(au - 0.5)))

    model = SharedPrivateModel(in_d, len(valid), hid=128, private_hid=64)
    train_shared_private(model, valid, weights, epochs=20, freeze_after=5)

    model.eval()
    tgt_T = torch.tensor(tX, dtype=torch.float32)
    preds, ws = [], []
    with torch.no_grad():
        for i in range(len(valid)):
            preds.append(model.forward_expert(tgt_T, i).numpy())
            ws.append(weights[i])
    ws = np.array(ws, dtype=np.float32); ws = ws / ws.sum()
    P = np.stack(preds, axis=0)
    return (P * ws[:, None]).sum(axis=0)


def run_allsource_nn(clusters, tX, in_d):
    valid = [(cx, cy) for cx, cy in clusters if len(cx) >= 8]
    if not valid:
        return np.full(len(tX), 0.5)
    all_sX = np.vstack([cx for cx, cy in valid])
    all_sy = np.concatenate([cy for cx, cy in valid])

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


N_REPS = 3


def main():
    print("=" * 60)
    print("SP-DiMoE EFFORT-AWARE EVALUATION (RQ5)")
    print("=" * 60)

    all_proj = load_all(DATA_DIR)
    results = []

    for ds, names in GROUPS.items():
        avail = [n for n in names if n in all_proj]
        if len(avail) < 2: continue

        allX = np.vstack([all_proj[n][0] for n in avail])
        sc = MinMaxScaler().fit(allX)
        scaled = {n: (sc.transform(all_proj[n][0]), all_proj[n][1]) for n in avail}

        for target in avail:
            tX, ty = scaled[target]
            loc = load_loc(target)
            if loc is None or len(loc) != len(ty):
                print(f"  {target}: LOC mismatch, skip", flush=True)
                continue

            source_names = [n for n in avail if n != target]
            in_d = tX.shape[1]

            for rep in range(N_REPS):
                seed = rep * 42 + 7
                rng = np.random.RandomState(seed)
                balanced = {n: smote(scaled[n][0], scaled[n][1], rng) for n in avail}
                clusters = [balanced[s] for s in source_names]

                torch.manual_seed(seed)
                sp_scores = run_sp_dimoe(clusters, tX, in_d, rng)

                torch.manual_seed(seed)
                nn_scores = run_allsource_nn(clusters, tX, in_d)

                for method, scores in [('SP-DiMoE', sp_scores), ('AllSourceNN', nn_scores)]:
                    p20 = popt_at_k(ty, scores, loc, 0.2)
                    ifa_val = ifa(ty, scores)
                    r20 = recall_at_k_loc(ty, scores, loc, 0.2)
                    results.append({
                        'target': target, 'dataset': ds, 'rep': rep,
                        'method': method,
                        'Popt20': p20, 'IFA': ifa_val, 'Recall20LOC': r20
                    })

            sp_p20 = np.nanmean([r['Popt20'] for r in results if r['target']==target and r['method']=='SP-DiMoE'])
            sp_ifa = np.mean([r['IFA'] for r in results if r['target']==target and r['method']=='SP-DiMoE'])
            nn_p20 = np.nanmean([r['Popt20'] for r in results if r['target']==target and r['method']=='AllSourceNN'])
            print(f"  [{ds}] {target:<22} SP: Popt={sp_p20:.4f} IFA={sp_ifa:.0f}  NN: Popt={nn_p20:.4f}", flush=True)

    # Summary
    print("\n" + "="*60)
    print("EFFORT-AWARE SUMMARY")
    print("="*60)
    by_method = defaultdict(lambda: defaultdict(list))
    for r in results:
        for k in ['Popt20', 'IFA', 'Recall20LOC']:
            v = r[k]
            if not np.isnan(v):
                by_method[r['method']][k].append(v)

    print(f"{'Method':<15} {'Popt@20%':>10} {'IFA':>6} {'R@20%LOC':>10}")
    print("-"*45)
    for m in ['SP-DiMoE', 'AllSourceNN']:
        if m not in by_method: continue
        d = by_method[m]
        print(f"{m:<15} {np.mean(d['Popt20']):>10.4f} {np.mean(d['IFA']):>6.1f} {np.mean(d['Recall20LOC']):>10.4f}")

    # Save
    out_csv = 'results/sp_effort_results.csv'
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['target','dataset','rep','method','Popt20','IFA','Recall20LOC'])
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f"\nSaved → {out_csv}")


if __name__ == "__main__":
    main()
