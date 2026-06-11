"""SP-DiMoE Leave-One-Out Ablation.

Configs:
  SP_full:       Full SP-DiMoE (shared encoder + private heads + DIS gate, freeze=5)
  SP_no_private: Remove private heads -> shared encoder + single shared head
  SP_no_gate:    Remove DIS gate -> uniform weights
  SP_no_freeze:  Remove freeze -> joint training for all 20 epochs

Note: "remove shared encoder" = independent experts = old V3 (data already in moe_30rep_results.csv)

Usage:
  python3 experiment_sp_ablation.py
"""
from __future__ import annotations
import argparse, csv, os, sys, time, multiprocessing as mp
from collections import defaultdict
import warnings

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score, matthews_corrcoef, f1_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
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
        if private_hid > 0:
            self.heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(hid, private_hid), nn.ReLU(), nn.Dropout(dr),
                    nn.Linear(private_hid, 1))
                for _ in range(n_experts)])
        else:
            self.heads = nn.ModuleList([
                nn.Linear(hid, 1) for _ in range(n_experts)])

    def forward_expert(self, x, idx):
        feat = self.shared(x)
        return torch.sigmoid(self.heads[idx](feat)).squeeze(-1)


def train_shared_private(model, clusters, weights, epochs=20, lr=1e-3, bs=64,
                         freeze_after=0):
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


def run_sp_ablation(clusters, target_X, in_d, rng, private_hid, epochs,
                     freeze_after, use_dis=True, shared_head=False):
    valid = [(cx, cy) for cx, cy in clusters if len(cx) >= 8]
    if not valid:
        return np.full(len(target_X), 0.5, dtype=np.float32)

    if use_dis:
        dis_weights = []
        for cx, cy in valid:
            au = dics_auc(cx, target_X, rng)
            dis_weights.append(max(0.05, 1.0 - 2 * abs(au - 0.5)))
    else:
        dis_weights = [1.0] * len(valid)

    if shared_head:
        model = SharedPrivateModel(in_d, 1, hid=128, private_hid=private_hid)
        train_clusters = valid
        train_weights = dis_weights
        source_data = []
        for i, (cx, cy) in enumerate(train_clusters):
            Xt = torch.tensor(cx, dtype=torch.float32)
            yt = torch.tensor(cy, dtype=torch.float32)
            wt = torch.full((len(cx),), train_weights[i], dtype=torch.float32)
            source_data.append((Xt, yt, wt, 0))
        model.train()
        opt_obj = optim.Adam(model.parameters(), lr=1e-3)
        bce = nn.BCELoss(reduction='none')
        for ep in range(epochs):
            if freeze_after > 0 and ep == freeze_after:
                for p in model.shared.parameters():
                    p.requires_grad = False
                opt_obj = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
            for Xt, yt, wt, idx in source_data:
                ds = TensorDataset(Xt, yt, wt)
                dl = DataLoader(ds, batch_size=64, shuffle=True)
                for bX, by, bw in dl:
                    opt_obj.zero_grad()
                    pred = model.forward_expert(bX, idx)
                    loss = bce(pred, by)
                    loss = (loss * bw).sum() / (bw.sum() + 1e-8)
                    loss.backward()
                    opt_obj.step()
        model.eval()
        tgt_T = torch.tensor(target_X, dtype=torch.float32)
        with torch.no_grad():
            return model.forward_expert(tgt_T, 0).numpy()
    else:
        model = SharedPrivateModel(in_d, len(valid), hid=128, private_hid=private_hid)
        train_shared_private(model, valid, dis_weights, epochs=epochs,
                             freeze_after=freeze_after)
        model.eval()
        tgt_T = torch.tensor(target_X, dtype=torch.float32)
        preds, ws = [], []
        with torch.no_grad():
            for i in range(len(valid)):
                preds.append(model.forward_expert(tgt_T, i).numpy())
                ws.append(dis_weights[i])
        ws = np.array(ws, dtype=np.float32); ws = ws / ws.sum()
        P = np.stack(preds, axis=0)
        return (P * ws[:, None]).sum(axis=0)


ABLATION_CONFIGS = {
    "SP_full":       {"private_hid": 64, "epochs": 20, "freeze_after": 5, "use_dis": True,  "shared_head": False},
    "SP_no_private": {"private_hid": 64, "epochs": 20, "freeze_after": 5, "use_dis": True,  "shared_head": True},
    "SP_no_gate":    {"private_hid": 64, "epochs": 20, "freeze_after": 5, "use_dis": False, "shared_head": False},
    "SP_no_freeze":  {"private_hid": 64, "epochs": 20, "freeze_after": 0, "use_dis": True,  "shared_head": False},
}

CONFIGS = {name: (cfg["private_hid"], cfg["epochs"], cfg["freeze_after"]) for name, cfg in ABLATION_CONFIGS.items()}


def make_method(cfg_name):
    cfg = ABLATION_CONFIGS[cfg_name]
    def method_fn(clusters, target_X, in_d, rng, mmd_lam, epochs):
        return run_sp_ablation(clusters, target_X, in_d, rng,
                               cfg["private_hid"], cfg["epochs"], cfg["freeze_after"],
                               cfg["use_dis"], cfg["shared_head"])
    return method_fn

METHODS = {name: make_method(name) for name in CONFIGS}


def worker(task):
    rep, ds, target_name, group_data, args_dict = task
    repeat_seed = args_dict['seed'] + rep
    methods = args_dict['methods']

    torch.set_num_threads(1)
    torch.manual_seed(repeat_seed * 1009 + sum(ord(c) for c in ds))
    rng = np.random.RandomState(repeat_seed * 1009 + sum(ord(c) for c in ds))

    allX = np.vstack([X for X,_ in group_data.values()])
    sc = MinMaxScaler().fit(allX)
    scaled = {n: (sc.transform(X), y) for n,(X,y) in group_data.items()}
    balanced = {n: smote(X, y, rng) for n,(X,y) in scaled.items()}
    cluster_map = {n: [(bX, by)] for n,(bX,by) in balanced.items()}

    tX, ty = scaled[target_name]
    source_names = [n for n in group_data if n != target_name]
    in_d = tX.shape[1]
    all_clusters = []
    for s in source_names:
        all_clusters.extend(cluster_map[s])

    results = []
    target_idx = list(group_data.keys()).index(target_name)
    for m in methods:
        if m not in METHODS: continue
        method_seed = repeat_seed * 1000003 + target_idx * 9176 + sum(ord(c) for c in m)
        torch.manual_seed(method_seed)
        np.random.seed(method_seed % (2**31))
        method_rng = np.random.RandomState(method_seed % (2**31))
        t0 = time.time()
        try:
            scores = METHODS[m](all_clusters, tX, in_d, method_rng,
                                args_dict['mmd_lambda'], args_dict['epochs'])
            res = evaluate(scores, ty)
        except Exception as e:
            print(f"  FAIL [{ds}/{target_name}/{m}]: {e}", flush=True)
            res = {"auc":0.5,"mcc":0.0,"f1":0.0,"precision":0.0,"recall":0.0,"best_f1":0.0}
        res.update({"dataset":ds, "repeat":rep, "method":m, "target":target_name,
                    "t_sec":time.time()-t0})
        results.append(res)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/paper25")
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mmd-lambda", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--methods", default=None)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--output-csv", default="results/sp_ablation_results.csv")
    ap.add_argument("--summary-csv", default="results/sp_ablation_summary.csv")
    args = ap.parse_args()

    print(f"[main] loading data from {args.data_dir}", flush=True)
    all_proj = load_all(args.data_dir)
    print(f"[main] loaded {len(all_proj)} projects", flush=True)

    groups = {}
    for ds, names in PAPER_PROJECT_GROUPS.items():
        av = [n for n in names if n in all_proj]
        if len(av) >= 2: groups[ds] = av

    methods = list(METHODS.keys()) if not args.methods else args.methods.split(",")
    print(f"[main] methods ({len(methods)}): {methods}", flush=True)
    print(f"[main] repeats: {args.repeats}", flush=True)
    args_dict = {'seed':args.seed, 'methods':methods, 'mmd_lambda':args.mmd_lambda, 'epochs':args.epochs}

    tasks = []
    for rep in range(args.repeats):
        for ds, names in groups.items():
            group_data = {n: all_proj[n] for n in names}
            for t in names:
                tasks.append((rep, ds, t, group_data, args_dict))
    total = len(tasks)
    print(f"[main] total tasks: {total} (each runs {len(methods)} methods)", flush=True)

    t_start = time.time()
    all_results = []
    n_done = 0
    fieldnames = ["dataset","repeat","method","target",
                  "auc","mcc","f1","precision","recall","best_f1","t_sec"]
    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    csv_f = open(args.output_csv, "w", newline="")
    csv_w = csv.DictWriter(csv_f, fieldnames=fieldnames)
    csv_w.writeheader()
    csv_f.flush()

    print(f"[main] starting pool with {args.processes} processes", flush=True)
    with mp.Pool(processes=args.processes) as pool:
        for batch in pool.imap_unordered(worker, tasks, chunksize=1):
            all_results.extend(batch)
            for r in batch:
                csv_w.writerow(r)
            csv_f.flush()
            n_done += 1
            if n_done % 25 == 0 or n_done == total:
                elapsed = time.time() - t_start
                rate = n_done / elapsed
                eta = (total - n_done) / max(rate, 1e-6)
                print(f"[main] {n_done}/{total} tasks done | {rate*60:.1f}/min | "
                      f"elapsed {elapsed/60:.1f}m | eta {eta/60:.1f}m", flush=True)
    csv_f.close()
    print(f"[main] saved -> {args.output_csv}", flush=True)

    by_method = defaultdict(lambda: defaultdict(list))
    for r in all_results:
        for k in ["auc","mcc","f1","precision","recall","best_f1"]:
            by_method[r['method']][k].append(r[k])
    with open(args.summary_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method","n","mean_auc","mean_mcc","mean_f1"])
        for m in methods:
            if m not in by_method: continue
            d = by_method[m]; n = len(d['auc'])
            w.writerow([m, n, f"{np.mean(d['auc']):.4f}", f"{np.mean(d['mcc']):.4f}",
                        f"{np.mean(d['f1']):.4f}"])

    print("\n" + "="*80)
    print(f"RESULTS ({args.repeats} reps, {total} tasks, {(time.time()-t_start)/60:.1f}m)")
    print("="*80)
    print(f"{'method':<24} {'config':>24} {'n':>5} {'AUC':>8} {'MCC':>8}")
    print("-"*72)
    for m in methods:
        if m not in by_method: continue
        d = by_method[m]
        phid, ep, fa = CONFIGS[m]
        cfg_str = f"h={phid} ep={ep} freeze={fa}"
        print(f"{m:<24} {cfg_str:>24} {len(d['auc']):>5} {np.mean(d['auc']):>8.4f} {np.mean(d['mcc']):>8.4f}")
    print(f"\nReference: SP_full AUC≈0.7839, V3 (independent experts) AUC≈0.7753")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
