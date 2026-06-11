"""SP-DiMoE multi-classifier validation (ASCSA Table V format).

Preprocessing: Per-project independent MinMax (ASCSA-aligned, no target leakage).

For each classifier in {DNN, LR, RF, SVM}:
  FPA:  Pool all sources -> train single classifier -> predict target
  SP:   Shared NN encoder (freeze@5) -> frozen features -> per-source private
        head of that classifier type -> DIS weighted aggregation

Usage:
  python3 experiment_sp_multi_clf.py --repeats 10 --processes 8
"""
from __future__ import annotations
import argparse, csv, os, time, multiprocessing as mp
from collections import defaultdict
import warnings

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, matthews_corrcoef, f1_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE as ImbSMOTE
warnings.filterwarnings("ignore")
torch.set_num_threads(1)

GROUPS = {
    "ReLink": ["apache", "safe", "zxing"],
    "AEEEM": ["equinox", "jdt", "lucene", "mylyn", "pde"],
    "JIRA": ["activemq-5.2.0", "derby-10.2.1.6", "groovy-1_5_7",
             "hbase-0.94.0", "hive-0.9.0", "jruby-1.1", "wicket-1.3.0.a-1"],
    "PROMISE": ["ant-1.3", "ivy-2.0", "jedit-4.1", "log4j-1.0",
                "synapse-1.2", "tomcat", "xalan-2.4"],
    "Kamei": ["bugzilla", "columba", "postgres"],
}

CSV_FIELDS = ["dataset", "repeat", "classifier", "method", "target",
              "auc", "mcc", "f1", "precision", "recall"]


def load_csv(p):
    ln = {"bug","bugs","defect","defective","label","class","is_defective"}
    mt = {"name","version","project","package","file","filename","class_name","classname"}
    with open(p, newline="", encoding="utf-8-sig") as f:
        rd = csv.reader(f); hd = next(rd)
        hl = [h.strip().lower() for h in hd]
        li = next((i for i, h in enumerate(hl) if h in ln), len(hd)-1)
        rw = [r for r in rd if len(r) == len(hd)]
    fi = []
    for i, h in enumerate(hl):
        if i == li or h in mt: continue
        try:
            for r in rw: float(r[i])
            fi.append(i)
        except: pass
    X, y = [], []
    for r in rw:
        try:
            features = [float(r[i]) for i in fi]
            if any(np.isnan(v) or np.isinf(v) for v in features):
                continue
            rl = r[li].strip().lower()
            try: l = 1 if float(rl) > 0 else 0
            except: l = 1 if rl in {"1","true","yes","buggy","defective"} else 0
            X.append(features)
            y.append(l)
        except: continue
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    # Remove duplicate instances (ASCSA preprocessing)
    if len(X) > 0:
        _, uidx = np.unique(X, axis=0, return_index=True)
        uidx = np.sort(uidx)
        X = X[uidx]; y = y[uidx]
    return X, y


def load_all(d):
    o = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".csv"):
            X, y = load_csv(os.path.join(d, f))
            if len(X) >= 10 and len(set(y)) == 2:
                o[f[:-4]] = (X, y)
    return o


def per_project_minmax(X):
    """Per-project independent MinMax normalization (ASCSA way)."""
    mn = X.min(axis=0); mx = X.max(axis=0)
    rng = mx - mn; rng[rng == 0] = 1.0
    return ((X - mn) / rng).astype(np.float32)


def smote(X, y, rng):
    """imblearn SMOTE (ASCSA-aligned)."""
    pos = (y == 1).sum(); neg = (y == 0).sum()
    if pos == 0 or neg == 0 or pos == neg:
        return X, y
    k = min(5, min(pos, neg) - 1)
    if k < 1:
        return X, y
    try:
        sm = ImbSMOTE(random_state=rng.randint(0, 100000), k_neighbors=k)
        Xr, yr = sm.fit_resample(X, y)
        return Xr.astype(np.float32), yr.astype(np.int64)
    except:
        return X, y


def dics_auc(src_X, tgt_X, rng, mx=200):
    n = min(len(src_X), len(tgt_X), mx)
    if n < 4: return 0.5
    si = rng.choice(len(src_X), n, replace=False)
    ti = rng.choice(len(tgt_X), n, replace=False)
    vn = max(1, int(n * 0.3))
    Xtr = np.vstack([src_X[si][vn:], tgt_X[ti][vn:]])
    ytr = np.concatenate([np.zeros(n - vn), np.ones(n - vn)])
    Xv = np.vstack([src_X[si][:vn], tgt_X[ti][:vn]])
    yv = np.concatenate([np.zeros(vn), np.ones(vn)])
    try:
        clf = LogisticRegression(max_iter=200, C=1.0, random_state=rng.randint(0, 100000))
        clf.fit(Xtr, ytr)
        return roc_auc_score(yv, clf.predict_proba(Xv)[:, 1])
    except:
        return 0.5


def evaluate(sc, y):
    pr = (sc >= 0.5).astype(int)
    try: a = roc_auc_score(y, sc)
    except: a = 0.5
    return {"auc": a, "mcc": matthews_corrcoef(y, pr),
            "f1": f1_score(y, pr, zero_division=0),
            "precision": precision_score(y, pr, zero_division=0),
            "recall": recall_score(y, pr, zero_division=0)}


class SharedEncoder(nn.Module):
    def __init__(self, in_d, hid=128, dr=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_d, hid), nn.ReLU(), nn.Dropout(dr),
            nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(dr))
        self.head = nn.Linear(hid, 1)

    def forward(self, x):
        return self.net(x)

    def forward_with_head(self, x):
        return torch.sigmoid(self.head(self.net(x))).squeeze(-1)


def train_shared_encoder(encoder, clusters, weights, epochs=20, freeze_after=5,
                         lr=1e-3, bs=64):
    encoder.train()
    opt = optim.Adam(encoder.parameters(), lr=lr)
    bce = nn.BCELoss(reduction='none')

    source_data = []
    for i, (cx, cy) in enumerate(clusters):
        Xt = torch.tensor(cx, dtype=torch.float32)
        yt = torch.tensor(cy, dtype=torch.float32)
        wt = torch.full((len(cx),), weights[i], dtype=torch.float32)
        source_data.append((Xt, yt, wt))

    for ep in range(epochs):
        if freeze_after > 0 and ep == freeze_after:
            for p in encoder.net.parameters():
                p.requires_grad = False
            opt = optim.Adam(filter(lambda p: p.requires_grad, encoder.parameters()), lr=lr)

        for Xt, yt, wt in source_data:
            ds = TensorDataset(Xt, yt, wt)
            dl = DataLoader(ds, batch_size=bs, shuffle=True)
            for bX, by, bw in dl:
                opt.zero_grad()
                pred = encoder.forward_with_head(bX)
                loss = bce(pred, by)
                loss = (loss * bw).sum() / (bw.sum() + 1e-8)
                loss.backward()
                opt.step()


def extract_features(encoder, X):
    encoder.eval()
    with torch.no_grad():
        return encoder(torch.tensor(X, dtype=torch.float32)).numpy()


def make_clf(name, seed):
    if name == "LR":
        return LogisticRegression(max_iter=500, C=1.0, random_state=seed)
    elif name == "RF":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    elif name == "SVM":
        return SVC(kernel='rbf', probability=True, random_state=seed)
    else:
        raise ValueError(name)


def worker(task):
    rep, ds_name, tn, gd, _ = task
    seed = 42 + rep * 1009 + sum(ord(c) for c in ds_name)
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)

    # ASCSA order: SMOTE first (on raw features), THEN per-project MinMax
    sn = [n for n in gd if n != tn]

    # SMOTE on raw features per source (ASCSA way: SMOTE before normalization)
    bl_raw = {}
    for s in sn:
        sx, sy = gd[s]
        bl_raw[s] = smote(sx, sy, rng)

    # Per-project independent MinMax AFTER SMOTE (ASCSA way)
    bl = {s: (per_project_minmax(bx), by) for s, (bx, by) in bl_raw.items()}
    tX, ty = per_project_minmax(gd[tn][0]), gd[tn][1]
    in_d = tX.shape[1]

    valid_sources = [s for s in sn
                     if len(bl[s][0]) >= 8 and len(set(bl[s][1])) >= 2]
    if not valid_sources:
        return []

    # Compute DIS weights
    dis_weights = []
    for s in valid_sources:
        au = dics_auc(bl[s][0], tX, rng)
        dis_weights.append(max(0.05, 1.0 - 2 * abs(au - 0.5)))

    clusters = [(bl[s][0], bl[s][1]) for s in valid_sources]
    pw = np.array(dis_weights)
    pw = pw / pw.sum()

    # ── Train shared NN encoder (freeze@5) ──
    encoder = SharedEncoder(in_d)
    train_shared_encoder(encoder, clusters, dis_weights, epochs=20, freeze_after=5)

    # Extract frozen features for all sources and target
    src_feats = {s: extract_features(encoder, bl[s][0]) for s in valid_sources}
    tgt_feats = extract_features(encoder, tX)

    results = []

    for clf_name in ['DNN', 'LR', 'RF', 'SVM']:
        clf_seed = seed + sum(ord(c) for c in clf_name)

        # ══════ FPA: pool all sources, single classifier ══════
        all_X = np.vstack([bl[s][0] for s in valid_sources])
        all_y = np.concatenate([bl[s][1] for s in valid_sources])

        if clf_name == 'DNN':
            torch.manual_seed(clf_seed)
            fpa_model = nn.Sequential(
                nn.Linear(in_d, 128), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(128, 1))
            fpa_model.train()
            opt = optim.Adam(fpa_model.parameters(), lr=1e-3)
            bce = nn.BCELoss()
            ds_t = TensorDataset(torch.tensor(all_X, dtype=torch.float32),
                                 torch.tensor(all_y, dtype=torch.float32))
            dl = DataLoader(ds_t, batch_size=64, shuffle=True)
            for ep in range(20):
                for bX, by in dl:
                    opt.zero_grad()
                    p = torch.sigmoid(fpa_model(bX)).squeeze(-1)
                    loss = bce(p, by)
                    loss.backward()
                    opt.step()
            fpa_model.eval()
            with torch.no_grad():
                fpa_scores = torch.sigmoid(
                    fpa_model(torch.tensor(tX, dtype=torch.float32))
                ).squeeze(-1).numpy()
        else:
            try:
                clf = make_clf(clf_name, clf_seed)
                clf.fit(all_X, all_y)
                prob = clf.predict_proba(tX)
                fpa_scores = prob[:, 1] if prob.shape[1] == 2 else np.full(len(tX), 0.5)
            except:
                fpa_scores = np.full(len(tX), 0.5)

        r = evaluate(fpa_scores, ty)
        r.update({"dataset": ds_name, "repeat": rep, "target": tn,
                  "method": f"FPA-{clf_name}", "classifier": clf_name})
        results.append(r)

        # ══════ SP: shared encoder + per-source private heads ══════
        if clf_name == 'DNN':
            # SP-DNN: full SP model with private MLP heads
            from experiment_sp_ablation import SharedPrivateModel, train_shared_private
            torch.manual_seed(clf_seed)
            sp_model = SharedPrivateModel(in_d, len(valid_sources), hid=128, private_hid=64)
            train_shared_private(sp_model, clusters, dis_weights, epochs=20, freeze_after=5)
            sp_model.eval()
            P = np.zeros((len(valid_sources), len(tX)))
            with torch.no_grad():
                tT = torch.tensor(tX, dtype=torch.float32)
                for i in range(len(valid_sources)):
                    P[i] = sp_model.forward_expert(tT, i).numpy()
            sp_scores = (P * pw[:, None]).sum(0)
        else:
            # SP-{LR,RF,SVM}: shared encoder features + per-source sklearn heads
            preds_list = []
            ws_list = []
            for i, s in enumerate(valid_sources):
                sf = src_feats[s]
                sy = bl[s][1]
                if len(sf) < 8 or len(set(sy)) < 2:
                    continue
                try:
                    clf2 = make_clf(clf_name, clf_seed + i)
                    clf2.fit(sf, sy)
                    prob2 = clf2.predict_proba(tgt_feats)
                    if prob2.shape[1] == 2:
                        preds_list.append(prob2[:, 1])
                        ws_list.append(pw[i])
                except:
                    continue

            if preds_list:
                ws_arr = np.array(ws_list)
                ws_arr = ws_arr / ws_arr.sum()
                sp_scores = (np.stack(preds_list, 0) * ws_arr[:, None]).sum(0)
            else:
                sp_scores = np.full(len(tX), 0.5)

        r2 = evaluate(sp_scores, ty)
        r2.update({"dataset": ds_name, "repeat": rep, "target": tn,
                   "method": f"SP-{clf_name}", "classifier": clf_name})
        results.append(r2)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/paper25")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--output-csv", default="results/sp_multi_clf_results.csv")
    ap.add_argument("--summary-csv", default="results/sp_multi_clf_summary.csv")
    args = ap.parse_args()

    all_proj = load_all(args.data_dir)
    groups = {ds: [n for n in names if n in all_proj]
              for ds, names in GROUPS.items()}
    groups = {ds: ns for ds, ns in groups.items() if len(ns) >= 2}

    tasks = []
    for rep in range(args.repeats):
        for ds, names in groups.items():
            gd = {n: all_proj[n] for n in names}
            for t in names:
                tasks.append((rep, ds, t, gd, {}))

    print(f"[main] Tasks: {len(tasks)}, repeats={args.repeats}", flush=True)
    print(f"[main] Normalization: per-project independent MinMax (ASCSA-aligned)",
          flush=True)

    # Write CSV header immediately
    with open(args.output_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()

    t0 = time.time()
    nd = 0

    with mp.Pool(processes=args.processes) as pool:
        for batch in pool.imap_unordered(worker, tasks, chunksize=1):
            # Append results immediately after each task completes
            with open(args.output_csv, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                for r in batch:
                    w.writerow(r)
            nd += 1
            if nd % 25 == 0 or nd == len(tasks):
                el = time.time() - t0
                rate = nd / el * 60
                eta = (len(tasks) - nd) / max(nd / el, 1e-6) / 60
                print(f"  {nd}/{len(tasks)} | {rate:.1f}/min | eta {eta:.1f}m",
                      flush=True)

    print(f"\nSaved -> {args.output_csv}", flush=True)

    # Read back all results for summary
    all_results = []
    with open(args.output_csv) as f:
        all_results = list(csv.DictReader(f))

    by_method = defaultdict(lambda: defaultdict(list))
    for r in all_results:
        for k in ['auc', 'mcc', 'f1', 'precision', 'recall']:
            by_method[r['method']][k].append(float(r[k]))

    metrics = ['auc', 'mcc', 'f1', 'precision', 'recall']
    print(f"\n{'Classifier':<10} {'Method':<10} " +
          " ".join(f'{m:>9}' for m in metrics))
    print("-" * 70)
    summary_rows = []
    for clf in ['DNN', 'LR', 'RF', 'SVM']:
        for method in [f'FPA-{clf}', f'SP-{clf}']:
            vals = {m: np.mean(by_method[method][m]) for m in metrics}
            print(f"{clf:<10} {method:<10} " +
                  " ".join(f'{vals[m]:>9.4f}' for m in metrics))
            row = {'classifier': clf, 'method': method}
            row.update({m: f'{vals[m]:.4f}' for m in metrics})
            summary_rows.append(row)
        fpa_auc = np.mean(by_method[f'FPA-{clf}']['auc'])
        sp_auc = np.mean(by_method[f'SP-{clf}']['auc'])
        d = (sp_auc - fpa_auc) / max(fpa_auc, 1e-8) * 100
        print(f"{'':>10} {'DELTA':>10} {d:>+9.2f}%")
        print()

    with open(args.summary_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            'classifier', 'method', 'auc', 'mcc', 'f1', 'precision', 'recall'])
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)
    print(f"Saved -> {args.summary_csv}", flush=True)


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
