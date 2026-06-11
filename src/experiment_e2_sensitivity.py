"""E2: Hyperparameter sensitivity — one-factor-at-a-time.

Sweeps: freeze_epoch, tau, epsilon, learning_rate, dropout.
Default config: freeze=5, tau=1.0, eps=0.05, lr=1e-3, dropout=0.2.
10 reps × 25 targets, multiprocessing.

Usage:
  python3 experiment_e2_sensitivity.py [--repeats 10] [--processes 8]
"""
import argparse, csv, os, sys, time, warnings, multiprocessing as mp
from collections import defaultdict

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

warnings.filterwarnings("ignore")
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score, matthews_corrcoef, f1_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
sys.path.insert(0, '.')

from experiment_moe import load_all, smote, dics_auc, PAPER_PROJECT_GROUPS
from experiment_sp_tuning import SharedPrivateModel, train_shared_private

DATA_DIR = 'data/paper25'
GROUPS = PAPER_PROJECT_GROUPS
OUT_CSV = 'results/e2_sensitivity_results.csv'
FIELDNAMES = ['target', 'dataset', 'rep', 'param', 'value', 'auc', 'mcc', 'f1']

DEFAULTS = {
    'freeze': 5,
    'tau': 1.0,
    'eps': 0.05,
    'lr': 1e-3,
    'dropout': 0.2,
}

SWEEPS = {
    'freeze':  [0, 1, 3, 5, 8, 10, 15, 20],
    'tau':     [0.1, 0.5, 1.0, 2.0, 5.0],
    'eps':     [0.0, 0.01, 0.05, 0.1, 0.2],
    'lr':      [1e-2, 5e-3, 1e-3, 5e-4, 1e-4],
    'dropout': [0.1, 0.2, 0.3, 0.4],
}


def run_dig_moe(clusters, target_X, in_d, rng, freeze, tau, eps, lr, dropout):
    valid = [(cx, cy) for cx, cy in clusters if len(cx) >= 8]
    if not valid:
        return np.full(len(target_X), 0.5)

    raw_dis = []
    for cx, cy in valid:
        au = dics_auc(cx, target_X, rng)
        raw_dis.append(1.0 - 2 * abs(au - 0.5))

    # Apply temperature softmax + floor
    dis_arr = np.array(raw_dis)
    exp_dis = np.exp(dis_arr / tau)
    softmax_w = exp_dis / (exp_dis.sum() + 1e-10)
    dis_weights = (1 - eps) * softmax_w + eps / len(valid)
    dis_weights = dis_weights.tolist()

    model = SharedPrivateModel(in_d, len(valid), hid=128, private_hid=64, dr=dropout)
    train_shared_private(model, valid, dis_weights, epochs=20,
                         freeze_after=freeze, lr=lr)

    model.eval()
    tgt_T = torch.tensor(target_X, dtype=torch.float32)
    preds, ws = [], []
    with torch.no_grad():
        for i in range(len(valid)):
            preds.append(model.forward_expert(tgt_T, i).numpy())
            ws.append(dis_weights[i])
    ws = np.array(ws); ws = ws / ws.sum()
    return (np.stack(preds, 0) * ws[:, None]).sum(0)


def worker(task):
    rep, ds, target_name, group_data_raw, param, value = task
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
    clusters = [balanced[sn] for sn in source_names]

    cfg = dict(DEFAULTS)
    cfg[param] = value

    try:
        scores = run_dig_moe(clusters, tX, in_d, rng,
                             freeze=cfg['freeze'], tau=cfg['tau'],
                             eps=cfg['eps'], lr=cfg['lr'],
                             dropout=cfg['dropout'])
        auc = roc_auc_score(ty, scores)
        yhat = (scores >= 0.5).astype(int)
        mcc = matthews_corrcoef(ty, yhat)
        f1 = f1_score(ty, yhat, zero_division=0)
    except Exception:
        auc, mcc, f1 = 0.5, 0.0, 0.0

    return {
        'target': target_name, 'dataset': ds, 'rep': rep,
        'param': param, 'value': value,
        'auc': auc, 'mcc': mcc, 'f1': f1,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--processes', type=int, default=8)
    args = ap.parse_args()

    total_configs = sum(len(v) for v in SWEEPS.values())
    print("=" * 70)
    print(f"E2: HYPERPARAMETER SENSITIVITY ({total_configs} configs × {args.repeats} reps)")
    print("=" * 70)
    for p, vals in SWEEPS.items():
        print(f"  {p}: {vals}  (default={DEFAULTS[p]})")

    all_proj = load_all(DATA_DIR)

    tasks = []
    for ds, names in GROUPS.items():
        avail = [n for n in names if n in all_proj]
        if len(avail) < 2:
            continue
        group_data = {n: all_proj[n] for n in avail}

        for target in avail:
            for rep in range(args.repeats):
                for param, values in SWEEPS.items():
                    for val in values:
                        tasks.append((rep, ds, target, group_data, param, val))

    print(f"Total tasks: {len(tasks)}")

    with open(OUT_CSV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()

    done = 0
    t0 = time.time()
    with mp.Pool(args.processes) as pool:
        for result in pool.imap_unordered(worker, tasks):
            with open(OUT_CSV, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=FIELDNAMES)
                w.writerow(result)
            done += 1
            if done % 100 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                eta = elapsed / done * (len(tasks) - done) if done > 0 else 0
                print(f"  [{done}/{len(tasks)}] {elapsed:.0f}s elapsed, ETA {eta:.0f}s", flush=True)

    print(f"\nDone in {time.time() - t0:.0f}s")
    print(f"Saved -> {OUT_CSV}")

    # Summary per param
    results = []
    with open(OUT_CSV, newline='') as f:
        for row in csv.DictReader(f):
            row['auc'] = float(row['auc'])
            row['mcc'] = float(row['mcc'])
            row['value'] = float(row['value'])
            results.append(row)

    for param in SWEEPS:
        print(f"\n--- {param} (default={DEFAULTS[param]}) ---")
        print(f"  {'Value':>10} {'AUC':>8} {'MCC':>8}")
        for val in SWEEPS[param]:
            subset = [r for r in results if r['param'] == param and abs(r['value'] - val) < 1e-8]
            if subset:
                mean_auc = np.mean([r['auc'] for r in subset])
                mean_mcc = np.mean([r['mcc'] for r in subset])
                marker = " <-- default" if abs(val - DEFAULTS[param]) < 1e-8 else ""
                print(f"  {val:>10} {mean_auc:>8.4f} {mean_mcc:>8.4f}{marker}")


if __name__ == "__main__":
    main()
