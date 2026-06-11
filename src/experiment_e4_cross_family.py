"""E4: Cross-family transfer with shared feature space.

Only ReLink <-> JIRA have overlapping features (26 Understand metrics).
Two transfer settings:
  G1: ReLink(sources) -> JIRA(targets)
  G2: JIRA(sources) -> ReLink(targets)

Methods: DIG-MoE, Indep-MoE, DSSDPP, MASTER, BurakFilter, CORAL, DeepCORAL.
10 reps, incremental CSV output.

Usage:
  python3 experiment_e4_cross_family.py [--repeats 10] [--processes 8]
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

from experiment_moe import smote, dics_auc, DefectDNN, mmd_loss
from experiment_sp_tuning import SharedPrivateModel, train_shared_private
from experiment_baselines_published import (
    master_predict, burak_filter_predict, dssdpp_predict)
from experiment_more_baselines import run_coral, run_deep_coral
from experiment_effort_aware import load_loc, popt_at_k, ifa, recall_at_k_loc

DATA_DIR = 'data/paper25'
OUT_CSV = 'results/e4_cross_family_results.csv'
FIELDNAMES = ['setting', 'target', 'rep', 'method', 'auc', 'mcc', 'f1',
              'Popt20', 'IFA', 'Recall20LOC']

COMMON_FEATURES = [
    'AvgCyclomatic', 'AvgCyclomaticModified', 'AvgCyclomaticStrict',
    'AvgEssential', 'AvgLine', 'AvgLineBlank', 'AvgLineCode',
    'AvgLineComment', 'CountLine', 'CountLineBlank', 'CountLineCode',
    'CountLineCodeDecl', 'CountLineCodeExe', 'CountLineComment',
    'CountSemicolon', 'CountStmt', 'CountStmtDecl', 'CountStmtExe',
    'MaxCyclomatic', 'MaxCyclomaticModified', 'MaxCyclomaticStrict',
    'RatioCommentToCode', 'SumCyclomatic', 'SumCyclomaticModified',
    'SumCyclomaticStrict', 'SumEssential',
]

RELINK = ["apache", "safe", "zxing"]
JIRA = ["activemq-5.2.0", "derby-10.2.1.6", "groovy-1_5_7", "hbase-0.94.0",
        "hive-0.9.0", "jruby-1.1", "wicket-1.3.0.a-1"]


def load_project_common(name):
    path = os.path.join(DATA_DIR, f'{name}.csv')
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        col_map = {h.lower().strip(): h for h in header}

        label_names = {"bug", "bugs", "defect", "defective", "label", "class", "is_defective"}
        label_col = None
        for h in header:
            if h.lower().strip() in label_names:
                label_col = h
                break
        if label_col is None:
            label_col = header[-1]

        feat_cols = []
        for cf in COMMON_FEATURES:
            actual = col_map.get(cf.lower())
            if actual:
                feat_cols.append(actual)

        X, y = [], []
        for row in reader:
            try:
                x = [float(row[c]) for c in feat_cols]
                rl = row[label_col].strip().lower()
                try:
                    lab = 1 if float(rl) > 0 else 0
                except:
                    lab = 1 if rl in {"1", "true", "yes", "buggy", "defective"} else 0
                X.append(x)
                y.append(lab)
            except:
                continue
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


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


def run_indep_moe(bal_sources, target_X, in_d, rng, seed):
    preds_experts, ws = [], []
    for sx, sy in bal_sources:
        if len(sx) < 8:
            continue
        au = dics_auc(sx, target_X, rng)
        w = max(0.05, 1.0 - 2 * abs(au - 0.5))
        ws.append(w)
        torch.manual_seed(seed)
        model = DefectDNN(in_d); model.train()
        opt = optim.Adam(model.parameters(), lr=1e-3)
        bce = nn.BCELoss()
        loader = DataLoader(TensorDataset(
            torch.tensor(sx, dtype=torch.float32),
            torch.tensor(sy, dtype=torch.float32)), batch_size=64, shuffle=True)
        tgt_T = torch.tensor(target_X, dtype=torch.float32)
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
    return np.full(len(target_X), 0.5)


def worker(task):
    setting, target_name, source_names, all_data, rep = task
    torch.set_num_threads(1)
    seed = rep * 42 + 7
    rng = np.random.RandomState(seed * 1009 + sum(ord(c) for c in target_name))

    all_names = source_names + [target_name]
    allX = np.vstack([all_data[n][0] for n in all_names])
    sc = MinMaxScaler().fit(allX)
    scaled = {n: (sc.transform(all_data[n][0]), all_data[n][1]) for n in all_names}

    tX, ty = scaled[target_name]
    in_d = tX.shape[1]

    balanced = {}
    for sn in source_names:
        balanced[sn] = smote(scaled[sn][0], scaled[sn][1], rng)

    bal_sources_list = [balanced[sn] for sn in source_names]
    all_sX = np.vstack([b[0] for b in bal_sources_list])
    all_sy = np.concatenate([b[1] for b in bal_sources_list])

    loc = load_loc(target_name)
    has_loc = loc is not None and len(loc) == len(ty)

    method_fns = {
        'DIG-MoE': lambda: run_dig_moe(bal_sources_list, tX, in_d, rng),
        'Indep-MoE': lambda: run_indep_moe(bal_sources_list, tX, in_d, rng, seed),
        'DSSDPP': lambda: dssdpp_predict(bal_sources_list, source_names, tX, rng),
        'MASTER': lambda: master_predict(bal_sources_list, tX, rng),
        'BurakFilter': lambda: burak_filter_predict(bal_sources_list, tX, rng),
        'CORAL': lambda: run_coral(all_sX, all_sy, tX, ty, rng),
        'DeepCORAL': lambda: run_deep_coral(all_sX, all_sy, tX, ty, seed),
    }

    results = []
    for method_name, method_fn in method_fns.items():
        try:
            scores = method_fn()
            auc = roc_auc_score(ty, scores)
            yhat = (scores >= 0.5).astype(int)
            mcc = matthews_corrcoef(ty, yhat)
            f1 = f1_score(ty, yhat, zero_division=0)
        except Exception:
            scores = np.full(len(tX), 0.5)
            auc, mcc, f1 = 0.5, 0.0, 0.0

        if has_loc:
            p20 = popt_at_k(ty, scores, loc, 0.2)
            ifa_val = ifa(ty, scores)
            r20 = recall_at_k_loc(ty, scores, loc, 0.2)
        else:
            p20, ifa_val, r20 = float('nan'), -1, float('nan')

        results.append({
            'setting': setting, 'target': target_name, 'rep': rep,
            'method': method_name,
            'auc': auc, 'mcc': mcc, 'f1': f1,
            'Popt20': p20, 'IFA': ifa_val, 'Recall20LOC': r20,
        })
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--processes', type=int, default=8)
    args = ap.parse_args()

    print("=" * 70)
    print(f"E4: CROSS-FAMILY TRANSFER (ReLink <-> JIRA, {args.repeats} reps)")
    print("=" * 70)

    all_data = {}
    for name in RELINK + JIRA:
        X, y = load_project_common(name)
        all_data[name] = (X, y)
        print(f"  {name}: {X.shape[0]} instances, {X.shape[1]} features, "
              f"{y.sum()} bugs ({y.mean()*100:.1f}%)")

    settings = [
        ('ReLink->JIRA', RELINK, JIRA),
        ('JIRA->ReLink', JIRA, RELINK),
    ]

    tasks = []
    for setting_name, src_family, tgt_family in settings:
        for target in tgt_family:
            for rep in range(args.repeats):
                tasks.append((setting_name, target, src_family, all_data, rep))

    print(f"\nTotal tasks: {len(tasks)}")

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
            if done % 10 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                eta = elapsed / done * (len(tasks) - done) if done > 0 else 0
                print(f"  [{done}/{len(tasks)}] {elapsed:.0f}s elapsed, ETA {eta:.0f}s",
                      flush=True)

    print(f"\nDone in {time.time() - t0:.0f}s")
    print(f"Saved -> {OUT_CSV}")

    # Summary
    results = []
    with open(OUT_CSV, newline='') as f:
        for row in csv.DictReader(f):
            row['auc'] = float(row['auc'])
            row['mcc'] = float(row['mcc'])
            row['f1'] = float(row['f1'])
            results.append(row)

    for setting_name, _, _ in settings:
        print(f"\n--- {setting_name} ---")
        print(f"  {'Method':<15} {'AUC':>8} {'MCC':>8} {'F1':>8}")
        print("  " + "-" * 43)
        method_order = ['DIG-MoE', 'Indep-MoE', 'DSSDPP', 'MASTER',
                        'BurakFilter', 'CORAL', 'DeepCORAL']
        for m in method_order:
            subset = [r for r in results
                      if r['setting'] == setting_name and r['method'] == m]
            if subset:
                auc = np.mean([r['auc'] for r in subset])
                mcc = np.mean([r['mcc'] for r in subset])
                f1 = np.mean([r['f1'] for r in subset])
                print(f"  {m:<15} {auc:>8.4f} {mcc:>8.4f} {f1:>8.4f}")


if __name__ == "__main__":
    main()
