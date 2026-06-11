"""Leave-One-Out Ablation + Component Interaction for DiMoE.

Configurations (all 25 projects × 30 repeats):

Single removal (leave-one-out):
  L0: Full DiMoE        = A+B+C  (expert + DIS gate + per-expert MMD)  → reuse V3
  L1: −Expert            = B+C    (shared + DIS weight + global MMD)    → reuse V1
  L2: −Gate              = A+C    (expert + uniform + per-expert MMD)   → reuse V2
  L3: −MMD               = A+B    (expert + DIS gate + no MMD, λ=0)    → NEW

Double removal (component interaction):
  D1: −Expert −Gate      = C only (shared + uniform + global MMD)       → reuse AllSourceMMD
  D2: −Expert −MMD       = B only (shared + DIS weight + no MMD)        → NEW
  D3: −Gate −MMD          = A only (expert + uniform + no MMD)           → NEW

This script runs L3, D2, D3 (the three NEW configs).
L0/L1/L2/D1 are reused from existing 30-rep data.

Usage:
  python3 experiment_ablation_loo.py
"""
from __future__ import annotations
import os, sys, csv, time, warnings, multiprocessing as mp
from collections import defaultdict

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score, matthews_corrcoef, f1_score

sys.path.insert(0, '.')
from experiment_moe import (load_all, smote, dics_auc, DefectDNN, mmd_loss,
                             train_dnn_mmd_weighted, evaluate, PAPER_PROJECT_GROUPS)

DATA_DIR = 'data/paper25'
N_REPS = 30
N_PROCS = 8


def run_l3_expert_dics_nommd(clusters, target_X, input_dim, rng, epochs, device):
    """L3: per-source expert + DIS gate + NO MMD (λ=0)."""
    preds, ws = [], []
    for cx, cy in clusters:
        if len(cx) < 8:
            continue
        au = dics_auc(cx, target_X, rng)
        ds_score = 2 * abs(au - 0.5)
        w = max(0.05, 1.0 - ds_score)
        model = DefectDNN(input_dim)
        train_dnn_mmd_weighted(model, cx, cy, target_X, w=None,
                               epochs=epochs, mmd_lam=0.0, device=device)
        model.eval()
        with torch.no_grad():
            p = model(torch.tensor(target_X, dtype=torch.float32).to(device)).cpu().numpy()
        preds.append(p)
        ws.append(w)
    if not preds:
        return np.full(len(target_X), 0.5)
    ws = np.array(ws, dtype=np.float32)
    ws = ws / ws.sum()
    return (np.stack(preds, 0) * ws[:, None]).sum(0)


def run_d2_shared_dis_nommd(clusters, target_X, input_dim, rng, epochs, device):
    """D2: shared model + DIS sample weighting + NO MMD."""
    ws = []
    for cx, cy in clusters:
        if len(cx) < 4:
            au = 0.5
        else:
            au = dics_auc(cx, target_X, rng)
        ds_score = 2 * abs(au - 0.5)
        w = max(0.05, 1.0 - ds_score)
        ws.append(w)
    Xs, ys, sample_w = [], [], []
    for (cx, cy), w in zip(clusters, ws):
        Xs.append(cx)
        ys.append(cy)
        sample_w.append(np.full(len(cx), w, dtype=np.float32))
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    sw = np.concatenate(sample_w)
    model = DefectDNN(input_dim)
    train_dnn_mmd_weighted(model, X, y, target_X, w=sw,
                           epochs=epochs, mmd_lam=0.0, device=device)
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(target_X, dtype=torch.float32).to(device)).cpu().numpy()


def run_d3_expert_uniform_nommd(clusters, target_X, input_dim, rng, epochs, device):
    """D3: per-source expert + uniform weight + NO MMD."""
    preds = []
    for cx, cy in clusters:
        if len(cx) < 8:
            continue
        model = DefectDNN(input_dim)
        train_dnn_mmd_weighted(model, cx, cy, target_X, w=None,
                               epochs=epochs, mmd_lam=0.0, device=device)
        model.eval()
        with torch.no_grad():
            p = model(torch.tensor(target_X, dtype=torch.float32).to(device)).cpu().numpy()
        preds.append(p)
    if not preds:
        return np.full(len(target_X), 0.5)
    return np.mean(preds, axis=0)


ABLATION_METHODS = {
    'L3_ExpertDIS_noMMD': run_l3_expert_dics_nommd,
    'D2_SharedDIS_noMMD': run_d2_shared_dis_nommd,
    'D3_ExpertUnif_noMMD': run_d3_expert_uniform_nommd,
}


def worker_task(args):
    rep, ds, names, all_proj_data, method_name, seed_base = args
    rep_seed = seed_base + rep
    rng = np.random.RandomState(rep_seed * 1009 + sum(ord(c) for c in ds))
    torch.manual_seed(rep_seed * 1009 + sum(ord(c) for c in ds))

    allX = np.vstack([all_proj_data[n][0] for n in names])
    sc = MinMaxScaler().fit(allX)
    scaled = {n: (sc.transform(all_proj_data[n][0]), all_proj_data[n][1]) for n in names}
    balanced = {n: smote(X, y, rng) for n, (X, y) in scaled.items()}
    cluster_map = {n: [(bX, by)] for n, (bX, by) in balanced.items()}

    results = []
    for ti, tn in enumerate(names):
        tX, ty = scaled[tn]
        sn = [n for n in names if n != tn]
        in_d = tX.shape[1]
        all_clusters = []
        for s in sn:
            all_clusters.extend(cluster_map[s])

        method_seed = rep_seed * 1000003 + ti * 9176 + sum(ord(c) for c in method_name)
        torch.manual_seed(method_seed)
        np.random.seed(method_seed % (2**31))
        method_rng = np.random.RandomState(method_seed % (2**31))

        t0 = time.time()
        try:
            scores = ABLATION_METHODS[method_name](
                all_clusters, tX, in_d, method_rng, 20, 'cpu')
        except Exception as e:
            print(f"  FAIL [{ds}/{tn}/{method_name}]: {e}", flush=True)
            continue

        res = evaluate(scores, ty)
        res['dataset'] = ds
        res['repeat'] = rep
        res['method'] = method_name
        res['target'] = tn
        res['t_sec'] = time.time() - t0
        results.append(res)
    return results


def main():
    print("=" * 70)
    print("LEAVE-ONE-OUT ABLATION EXPERIMENT")
    print("=" * 70)

    all_proj = load_all(DATA_DIR)
    print(f"Loaded {len(all_proj)} projects")

    groups = {}
    for ds, names in PAPER_PROJECT_GROUPS.items():
        av = [n for n in names if n in all_proj]
        if len(av) >= 2:
            groups[ds] = av

    all_proj_data = {n: (all_proj[n][0], all_proj[n][1]) for n in all_proj}

    tasks = []
    for method_name in ABLATION_METHODS:
        for rep in range(N_REPS):
            for ds, names in groups.items():
                tasks.append((rep, ds, names, all_proj_data, method_name, 42))

    total = len(tasks)
    print(f"Total tasks: {total} ({len(ABLATION_METHODS)} methods × {N_REPS} reps × {len(groups)} datasets)")
    print(f"Using {N_PROCS} processes")

    t_start = time.time()
    all_rows = []
    done = 0

    with mp.Pool(N_PROCS) as pool:
        for batch_results in pool.imap_unordered(worker_task, tasks):
            all_rows.extend(batch_results)
            done += 1
            if done % 50 == 0:
                elapsed = time.time() - t_start
                rate = done / elapsed * 60
                eta = (total - done) / (done / elapsed) / 60
                print(f"  [{done}/{total}] {rate:.0f} tasks/min, ETA {eta:.1f} min", flush=True)

    print(f"\nTotal: {len(all_rows)} results in {(time.time()-t_start)/60:.1f} min")

    # Summary
    for m in ABLATION_METHODS:
        recs = [r for r in all_rows if r['method'] == m]
        aucs = [r['auc'] for r in recs]
        mccs = [r['mcc'] for r in recs]
        print(f"  {m}: n={len(recs)}, AUC={np.mean(aucs):.4f}±{np.std(aucs):.4f}, "
              f"MCC={np.mean(mccs):.4f}±{np.std(mccs):.4f}")

    # Save
    out_csv = 'results/ablation_loo_results.csv'
    with open(out_csv, 'w', newline='') as f:
        fieldnames = ['dataset', 'repeat', 'method', 'target',
                      'auc', 'mcc', 'f1', 'precision', 'recall', 'best_f1', 't_sec']
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        for r in all_rows:
            w.writerow(r)
    print(f"Saved → {out_csv}")


if __name__ == '__main__':
    main()
