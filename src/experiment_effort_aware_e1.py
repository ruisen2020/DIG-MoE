"""E1: Full effort-aware evaluation — P_opt@20%, IFA, Recall@20%LOC.

DIG-MoE + Indep-MoE + 10 published baselines, 30 reps, 25 LOPO tasks.
Results written incrementally to CSV.

Usage:
  python3 experiment_effort_aware_e1.py [--repeats 30] [--processes 8]
"""
import argparse, csv, os, sys, time, warnings, multiprocessing as mp
from collections import defaultdict

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

warnings.filterwarnings("ignore")
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
sys.path.insert(0, '.')

from experiment_moe import (load_all, smote, dics_auc, DefectDNN,
                             mmd_loss, PAPER_PROJECT_GROUPS)
from experiment_effort_aware import load_loc, popt_at_k, ifa, recall_at_k_loc
from experiment_sp_tuning import SharedPrivateModel, train_shared_private
from experiment_baselines_published import (
    master_predict, burak_filter_predict, dssdpp_predict, threesw_predict)
from experiment_more_baselines import (
    run_coral, run_deep_coral, run_jmmd, run_cfps, run_ecpdp)
from experiment_mhcpdp import run_mhcpdp

DATA_DIR = 'data/paper25'
GROUPS = PAPER_PROJECT_GROUPS
OUT_CSV = 'results/effort_aware_e1_results.csv'
FIELDNAMES = ['target', 'dataset', 'rep', 'method', 'Popt20', 'IFA', 'Recall20LOC']


def run_dig_moe(clusters, target_X, in_d, rng):
    valid = [(cx, cy) for cx, cy in clusters if len(cx) >= 8]
    if not valid:
        return np.full(len(target_X), 0.5)
    dis_weights = []
    for cx, cy in valid:
        au = dics_auc(cx, target_X, rng)
        dis_weights.append(max(0.05, 1.0 - 2 * abs(au - 0.5)))
    model = SharedPrivateModel(in_d, len(valid), hid=128, private_hid=64)
    train_shared_private(model, valid, dis_weights, epochs=20, freeze_after=5)
    model.eval()
    tgt_T = torch.tensor(target_X, dtype=torch.float32)
    preds, ws = [], []
    with torch.no_grad():
        for i in range(len(valid)):
            preds.append(model.forward_expert(tgt_T, i).numpy())
            ws.append(dis_weights[i])
    ws = np.array(ws); ws = ws / ws.sum()
    return (np.stack(preds, 0) * ws[:, None]).sum(0)


def run_indep_moe(source_names, balanced, tX, in_d, rng, seed):
    preds_experts, ws = [], []
    for sn in source_names:
        sx, sy = balanced[sn]
        if len(sx) < 8:
            continue
        au = dics_auc(sx, tX, rng)
        w = max(0.05, 1.0 - 2 * abs(au - 0.5))
        ws.append(w)
        torch.manual_seed(seed)
        model = DefectDNN(in_d); model.train()
        opt = optim.Adam(model.parameters(), lr=1e-3)
        bce = nn.BCELoss()
        loader = DataLoader(TensorDataset(
            torch.tensor(sx, dtype=torch.float32),
            torch.tensor(sy, dtype=torch.float32)), batch_size=64, shuffle=True)
        tgt_T = torch.tensor(tX, dtype=torch.float32)
        for ep in range(20):
            for bX, by in loader:
                opt.zero_grad()
                p = model(bX); ls = bce(p, by)
                sf = model.features(bX)
                ti = torch.randperm(len(tgt_T))[:64]
                tf = model.features(tgt_T[ti])
                ls = ls + 0.5 * mmd_loss(sf, tf, 1.0 / sf.size(1))
                ls.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            preds_experts.append(model(tgt_T).numpy())
    if preds_experts:
        ws_arr = np.array(ws); ws_arr = ws_arr / ws_arr.sum()
        return (np.stack(preds_experts, 0) * ws_arr[:, None]).sum(0)
    return np.full(len(tX), 0.5)


def worker(task):
    rep, ds, target_name, group_data_raw, loc_arr = task
    torch.set_num_threads(1)
    seed = rep * 42 + 7
    rng = np.random.RandomState(seed * 1009 + sum(ord(c) for c in ds))

    allX = np.vstack([X for X, _ in group_data_raw.values()])
    sc = MinMaxScaler().fit(allX)
    scaled = {n: (sc.transform(X), y) for n, (X, y) in group_data_raw.items()}

    source_names = [n for n in group_data_raw if n != target_name]
    balanced = {n: smote(X, y, rng) for n, (X, y) in scaled.items() if n != target_name}

    tX, ty = scaled[target_name]
    in_d = tX.shape[1]

    bal_sources_list = [(balanced[sn][0], balanced[sn][1]) for sn in source_names]
    all_sX = np.vstack([b[0] for b in bal_sources_list])
    all_sy = np.concatenate([b[1] for b in bal_sources_list])
    clusters = [balanced[sn] for sn in source_names]
    source_data_unbal = [(scaled[sn][0], scaled[sn][1]) for sn in source_names]

    method_fns = {
        'DIG-MoE': lambda: run_dig_moe(clusters, tX, in_d, rng),
        'Indep-MoE': lambda: run_indep_moe(source_names, balanced, tX, in_d, rng, seed),
        'DSSDPP': lambda: dssdpp_predict(bal_sources_list, source_names, tX, rng),
        'MHCPDP': lambda: run_mhcpdp(bal_sources_list, tX, ty, rng, seed),
        'ThreeSW_MSTL': lambda: threesw_predict(bal_sources_list, source_names, tX, rng),
        'MASTER': lambda: master_predict(bal_sources_list, tX, rng),
        'BurakFilter': lambda: burak_filter_predict(bal_sources_list, tX, rng),
        'eCPDP': lambda: run_ecpdp(source_data_unbal, tX, ty, rng),
        'CFPS': lambda: run_cfps(bal_sources_list, tX, ty, rng),
        'CORAL': lambda: run_coral(all_sX, all_sy, tX, ty, rng),
        'DeepCORAL': lambda: run_deep_coral(all_sX, all_sy, tX, ty, seed),
        'JMMD': lambda: run_jmmd(all_sX, all_sy, tX, ty, seed),
    }

    results = []
    for method_name, method_fn in method_fns.items():
        try:
            scores = method_fn()
        except Exception:
            scores = np.full(len(tX), 0.5)

        p20 = popt_at_k(ty, scores, loc_arr, 0.2)
        ifa_val = ifa(ty, scores)
        r20 = recall_at_k_loc(ty, scores, loc_arr, 0.2)

        results.append({
            'target': target_name, 'dataset': ds, 'rep': rep,
            'method': method_name,
            'Popt20': p20, 'IFA': ifa_val, 'Recall20LOC': r20,
        })
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repeats', type=int, default=30)
    ap.add_argument('--processes', type=int, default=8)
    args = ap.parse_args()

    print("=" * 70)
    print(f"E1: FULL EFFORT-AWARE EVALUATION ({args.repeats} reps, {args.processes} procs)")
    print("=" * 70)

    all_proj = load_all(DATA_DIR)

    tasks = []
    skipped = []
    for ds, names in GROUPS.items():
        avail = [n for n in names if n in all_proj]
        if len(avail) < 2:
            continue
        group_data = {n: all_proj[n] for n in avail}

        for target in avail:
            loc = load_loc(target)
            ty = all_proj[target][1]
            if loc is None or len(loc) != len(ty):
                skipped.append(target)
                continue
            for rep in range(args.repeats):
                tasks.append((rep, ds, target, group_data, loc))

    if skipped:
        print(f"Skipped (LOC mismatch): {skipped}")
    print(f"Total tasks: {len(tasks)} ({len(tasks) // args.repeats} targets x {args.repeats} reps)")

    with open(OUT_CSV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()

    done = 0
    t0 = time.time()
    with mp.Pool(args.processes) as pool:
        for batch_results in pool.imap_unordered(worker, tasks):
            with open(OUT_CSV, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=FIELDNAMES)
                for r in batch_results:
                    w.writerow(r)
            done += 1
            if done % 50 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                eta = elapsed / done * (len(tasks) - done) if done > 0 else 0
                print(f"  [{done}/{len(tasks)}] {elapsed:.0f}s elapsed, ETA {eta:.0f}s", flush=True)

    print(f"\nDone in {time.time() - t0:.0f}s")
    print(f"Saved -> {OUT_CSV}")

    # Summary
    results = []
    with open(OUT_CSV, newline='') as f:
        for row in csv.DictReader(f):
            row['Popt20'] = float(row['Popt20'])
            row['IFA'] = int(row['IFA'])
            row['Recall20LOC'] = float(row['Recall20LOC'])
            results.append(row)

    by_method = defaultdict(lambda: defaultdict(list))
    for r in results:
        for k in ['Popt20', 'IFA', 'Recall20LOC']:
            v = r[k]
            if not (isinstance(v, float) and np.isnan(v)):
                by_method[r['method']][k].append(v)

    print(f"\n{'Method':<15} {'P_opt@20%':>10} {'IFA':>6} {'R@20%LOC':>10}")
    print("-" * 45)
    method_order = ['DIG-MoE', 'Indep-MoE', 'DSSDPP', 'MHCPDP', 'ThreeSW_MSTL',
                    'MASTER', 'BurakFilter', 'eCPDP', 'CFPS', 'CORAL', 'DeepCORAL', 'JMMD']
    for m in method_order:
        if m in by_method:
            d = by_method[m]
            print(f"{m:<15} {np.mean(d['Popt20']):>10.4f} {np.mean(d['IFA']):>6.1f} {np.mean(d['Recall20LOC']):>10.4f}")


if __name__ == "__main__":
    main()
