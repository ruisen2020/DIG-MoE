"""SP-DiMoE gate granularity study.

Compare project-level vs sample-level DIS gating under the SP architecture.
12 variants: project / raw_sample / kNN_smoothed / convex_mix.

Usage:
  python3 experiment_sp_granularity.py --repeats 10 --processes 8
"""
from __future__ import annotations
import argparse, csv, os, time, multiprocessing as mp
from collections import defaultdict
import warnings
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score, matthews_corrcoef, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
warnings.filterwarnings("ignore"); torch.set_num_threads(1)

GROUPS = {"ReLink":["apache","safe","zxing"],"AEEEM":["equinox","jdt","lucene","mylyn","pde"],"JIRA":["activemq-5.2.0","derby-10.2.1.6","groovy-1_5_7","hbase-0.94.0","hive-0.9.0","jruby-1.1","wicket-1.3.0.a-1"],"PROMISE":["ant-1.3","ivy-2.0","jedit-4.1","log4j-1.0","synapse-1.2","tomcat","xalan-2.4"],"Kamei":["bugzilla","columba","postgres"]}

def load_csv(p):
    ln={"bug","bugs","defect","defective","label","class","is_defective"};mt={"name","version","project","package","file","filename","class_name","classname"}
    with open(p,newline="",encoding="utf-8-sig") as f:
        rd=csv.reader(f);hd=next(rd);hl=[h.strip().lower() for h in hd];li=next((i for i,h in enumerate(hl) if h in ln),len(hd)-1);rw=[r for r in rd if len(r)==len(hd)]
    fi=[i for i,h in enumerate(hl) if i!=li and h not in mt]
    fi2=[]
    for i in fi:
        try:
            for r in rw: float(r[i])
            fi2.append(i)
        except: pass
    X,y=[],[]
    for r in rw:
        try:
            X.append([float(r[i]) for i in fi2]);rl=r[li].strip().lower()
            try: l=1 if float(rl)>0 else 0
            except: l=1 if rl in {"1","true","yes","buggy","defective"} else 0
            y.append(l)
        except: continue
    return np.array(X,dtype=np.float32),np.array(y,dtype=np.int64)

def load_all(d):
    o={}
    for f in sorted(os.listdir(d)):
        if f.endswith(".csv"):
            X,y=load_csv(os.path.join(d,f))
            if len(X)>=10 and len(set(y))==2: o[f[:-4]]=(X,y)
    return o

def smote(X,y,rng):
    p=np.where(y==1)[0];n=np.where(y==0)[0]
    if len(p)==0 or len(n)==0: return X,y
    mi,ma=(p,n) if len(p)<len(n) else (n,p);mX=X[mi];my=y[mi];nn=len(ma)-len(mi)
    if nn<=0: return X,y
    s=[]
    for _ in range(nn):
        i=rng.randint(0,len(mX));pp=mX[i];dd=np.linalg.norm(mX-pp,axis=1);dd[i]=np.inf;k=min(5,len(mX)-1);ni=rng.choice(np.argsort(dd)[:k])
        s.append(pp+rng.uniform(0,1)*(mX[ni]-pp))
    X2=np.vstack([X,np.array(s,dtype=np.float32)]);y2=np.concatenate([y,np.full(nn,my[0],dtype=np.int64)])
    sh=rng.permutation(len(X2));return X2[sh],y2[sh]

def evaluate(sc,y):
    pr=(sc>=0.5).astype(int)
    try: a=roc_auc_score(y,sc)
    except: a=0.5
    return {"auc":a,"mcc":matthews_corrcoef(y,pr),"f1":f1_score(y,pr,zero_division=0)}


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


def train_sp(model, clusters, weights, epochs=20, freeze_after=5, lr=1e-3, bs=64):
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


def worker(task):
    rep, ds_name, tn, gd, _ = task
    rng = np.random.RandomState(42 + rep * 1009 + sum(ord(c) for c in ds_name))
    torch.manual_seed(42 + rep * 1009 + sum(ord(c) for c in ds_name))

    aX = np.vstack([X for X, _ in gd.values()])
    sc = MinMaxScaler().fit(aX)
    sd = {n: (sc.transform(X), y) for n, (X, y) in gd.items()}
    bl = {n: smote(X, y, rng) for n, (X, y) in sd.items()}
    tX, ty = sd[tn]
    sn = [n for n in gd if n != tn]
    ind = tX.shape[1]

    # Filter valid sources
    valid_sources = []
    for s in sn:
        sx, sy = bl[s]
        if len(sx) >= 8 and len(set(sy)) >= 2:
            valid_sources.append(s)

    if not valid_sources:
        return [{"auc": 0.5, "mcc": 0, "f1": 0, "dataset": ds_name,
                 "repeat": rep, "target": tn, "method": "none"}]

    M = len(valid_sources)

    # Train per-sample discriminators for sample-level DIS
    discs = []
    pws = []
    for s in valid_sources:
        sx, sy = bl[s]
        nd = min(len(sx), len(tX), 200)
        if nd < 4:
            discs.append(None)
            pws.append(1.0)
        else:
            si = rng.choice(len(sx), nd, replace=False)
            ti = rng.choice(len(tX), nd, replace=False)
            Xa = np.vstack([sx[si], tX[ti]])
            ya = np.concatenate([np.zeros(nd), np.ones(nd)])
            try:
                D = LogisticRegression(max_iter=200, C=1.0, random_state=rng.randint(0, 100000))
                D.fit(Xa, ya)
                discs.append(D)
                vn = max(1, int(nd * 0.3))
                Xv = np.vstack([sx[si[:vn]], tX[ti[:vn]]])
                yv = np.concatenate([np.zeros(vn), np.ones(vn)])
                au = roc_auc_score(yv, D.predict_proba(Xv)[:, 1])
                ds2 = 2 * abs(au - 0.5)
                pws.append(max(0.05, 1 - ds2))
            except:
                discs.append(None)
                pws.append(1.0)

    # Train SP model (shared encoder + private heads)
    clusters = [(bl[s][0], bl[s][1]) for s in valid_sources]
    model = SharedPrivateModel(ind, M)
    train_sp(model, clusters, pws, epochs=20, freeze_after=5)

    # Get per-expert predictions on target
    model.eval()
    P = np.zeros((M, len(tX)))
    with torch.no_grad():
        tT = torch.tensor(tX, dtype=torch.float32)
        for i in range(M):
            P[i] = model.forward_expert(tT, i).numpy()

    pw = np.array(pws[:M])
    pw = pw / pw.sum()

    # Raw sample-level DIS probs
    rp = np.zeros((M, len(tX)))
    for i, D in enumerate(discs[:M]):
        if D is not None:
            try:
                rp[i] = D.predict_proba(tX)[:, 1]
            except:
                rp[i] = 0.5
        else:
            rp[i] = 0.5

    # kNN index for smoothing
    km = min(100, len(tX) - 1)
    if km >= 2:
        nn_m = NearestNeighbors(n_neighbors=km)
        nn_m.fit(tX)
        _, nni = nn_m.kneighbors(tX)
    else:
        nni = np.arange(len(tX)).reshape(-1, 1).repeat(km, axis=1)

    results = []

    # 1. SP project-level (default)
    s = (P * pw[:, None]).sum(0)
    r = evaluate(s, ty)
    r.update({"dataset": ds_name, "repeat": rep, "target": tn, "method": "SP_Project"})
    results.append(r)

    # 2. SP raw sample-level
    dr = 1 - 2 * np.abs(rp - 0.5)
    Wr = np.exp(dr / 1.0)
    Wr = Wr / (Wr.sum(0, keepdims=True) + 1e-10)
    s = (P * Wr).sum(0)
    r = evaluate(s, ty)
    r.update({"dataset": ds_name, "repeat": rep, "target": tn, "method": "SP_Sample_Raw"})
    results.append(r)

    # 3. kNN smoothed
    for k in [10, 20, 50]:
        ku = min(k, km)
        sp = np.zeros_like(rp)
        for i in range(M):
            for j in range(len(tX)):
                sp[i, j] = rp[i, nni[j, :ku]].mean()
        ds_s = 1 - 2 * np.abs(sp - 0.5)
        Ws = np.exp(ds_s / 1.0)
        Ws = Ws / (Ws.sum(0, keepdims=True) + 1e-10)
        sk = (P * Ws).sum(0)
        r = evaluate(sk, ty)
        r.update({"dataset": ds_name, "repeat": rep, "target": tn, "method": f"SP_kNN_k{k}"})
        results.append(r)

    # 4. Convex mix: α * project + (1-α) * raw_sample
    for a in [0.3, 0.5, 0.7, 0.9]:
        Wm = a * pw[:, None] + (1 - a) * Wr
        Wm = Wm / (Wm.sum(0, keepdims=True) + 1e-10)
        sm = (P * Wm).sum(0)
        r = evaluate(sm, ty)
        r.update({"dataset": ds_name, "repeat": rep, "target": tn, "method": f"SP_Mix_a{a}"})
        results.append(r)

    # 5. kNN20 + convex mix
    ku2 = min(20, km)
    sp2 = np.zeros_like(rp)
    for i in range(M):
        for j in range(len(tX)):
            sp2[i, j] = rp[i, nni[j, :ku2]].mean()
    ds2 = 1 - 2 * np.abs(sp2 - 0.5)
    Ws2 = np.exp(ds2 / 1.0)
    Ws2 = Ws2 / (Ws2.sum(0, keepdims=True) + 1e-10)
    for a in [0.3, 0.5, 0.7]:
        Wc = a * pw[:, None] + (1 - a) * Ws2
        Wc = Wc / (Wc.sum(0, keepdims=True) + 1e-10)
        sc2 = (P * Wc).sum(0)
        r = evaluate(sc2, ty)
        r.update({"dataset": ds_name, "repeat": rep, "target": tn, "method": f"SP_kNN20_Mix_a{a}"})
        results.append(r)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/paper25")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--output-csv", default="results/sp_granularity_results.csv")
    args = ap.parse_args()

    all_proj = load_all(args.data_dir)
    groups = {ds: [n for n in names if n in all_proj] for ds, names in GROUPS.items()}
    groups = {ds: ns for ds, ns in groups.items() if len(ns) >= 2}

    tasks = []
    for rep in range(args.repeats):
        for ds, names in groups.items():
            gd = {n: all_proj[n] for n in names}
            for t in names:
                tasks.append((rep, ds, t, gd, {}))

    print(f"[main] Tasks: {len(tasks)}, repeats={args.repeats}", flush=True)
    t0 = time.time()
    results = []
    nd = 0

    with mp.Pool(processes=args.processes) as pool:
        for batch in pool.imap_unordered(worker, tasks, chunksize=1):
            results.extend(batch)
            nd += 1
            if nd % 25 == 0 or nd == len(tasks):
                el = time.time() - t0
                rate = nd / el * 60
                eta = (len(tasks) - nd) / max(nd / el, 1e-6) / 60
                print(f"  {nd}/{len(tasks)} | {rate:.1f}/min | eta {eta:.1f}m", flush=True)

    with open(args.output_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "repeat", "method", "target", "auc", "mcc", "f1"])
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f"\nSaved -> {args.output_csv}", flush=True)

    bm = defaultdict(lambda: defaultdict(list))
    for r in results:
        bm[r['method']]['auc'].append(r['auc'])
        bm[r['method']]['mcc'].append(r['mcc'])

    print(f"\n{'method':<24} {'n':>5} {'AUC':>8} {'MCC':>8}")
    print("-" * 50)
    sp_auc = np.mean(bm['SP_Project']['auc']) if 'SP_Project' in bm else 0
    for m in sorted(bm, key=lambda x: -np.mean(bm[x]['auc'])):
        d = bm[m]
        a = np.mean(d['auc'])
        flag = " *" if a > sp_auc + 0.001 else ""
        print(f"{m:<24} {len(d['auc']):>5} {a:>8.4f} {np.mean(d['mcc']):>8.4f}{flag}")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
