"""SP-DiMoE Negative Transfer Rate (NTR) Analysis.

Computes NTR: fraction of 25 targets where multi-source method performs
WORSE than the best single-source baseline.

Step 1: Train single-source DNN for each (source, target) pair (10 rep).
Step 2: Load SP-DiMoE + baseline means from existing CSVs.
Step 3: NTR = count(method < best_single_source) / 25

Usage:
  python3 experiment_sp_ntr.py
"""
import csv, os, warnings
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score, matthews_corrcoef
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
N_REPS = 10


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


def compute_single_source_baselines(all_proj):
    """Train single-source DNN for each (source, target) pair, return best per target."""
    best_single = {}

    for ds, names in PAPER_PROJECT_GROUPS.items():
        avail = [n for n in names if n in all_proj]
        if len(avail) < 2:
            continue

        allX = np.vstack([all_proj[n][0] for n in avail])
        sc = MinMaxScaler().fit(allX)
        scaled = {n: (sc.transform(all_proj[n][0]), all_proj[n][1]) for n in avail}

        for target in avail:
            tX, ty = scaled[target]
            source_names = [n for n in avail if n != target]
            in_d = tX.shape[1]
            best_auc, best_mcc, best_src = 0.0, -1.0, ""

            for sn in source_names:
                aucs, mccs = [], []
                for rep in range(N_REPS):
                    rng = np.random.RandomState(rep * 42 + 7)
                    sx, sy = smote(scaled[sn][0], scaled[sn][1], rng)
                    if len(sx) < 8:
                        continue

                    torch.manual_seed(rep * 42 + 7)
                    model = nn.Sequential(
                        nn.Linear(in_d, 128), nn.ReLU(), nn.Dropout(0.2),
                        nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.2),
                        nn.Linear(128, 1), nn.Sigmoid())
                    opt_m = optim.Adam(model.parameters(), lr=1e-3)
                    bce = nn.BCELoss()
                    loader = DataLoader(TensorDataset(
                        torch.tensor(sx, dtype=torch.float32),
                        torch.tensor(sy, dtype=torch.float32)),
                        batch_size=64, shuffle=True)

                    model.train()
                    for ep in range(20):
                        for bX, by in loader:
                            opt_m.zero_grad()
                            p = model(bX).squeeze(-1)
                            loss = bce(p, by)
                            loss.backward()
                            opt_m.step()

                    model.eval()
                    with torch.no_grad():
                        preds = model(torch.tensor(tX, dtype=torch.float32)).squeeze(-1).numpy()

                    try: a = roc_auc_score(ty, preds)
                    except: a = 0.5
                    yhat = (preds >= 0.5).astype(int)
                    mccs.append(matthews_corrcoef(ty, yhat))
                    aucs.append(a)

                mean_auc = np.mean(aucs) if aucs else 0.5
                mean_mcc = np.mean(mccs) if mccs else 0.0
                if mean_auc > best_auc:
                    best_auc = mean_auc
                    best_mcc = mean_mcc
                    best_src = sn

            best_single[target] = {'auc': best_auc, 'mcc': best_mcc, 'best_source': best_src}
            print(f"  [{ds}] {target:<22} best_single={best_src:<22} AUC={best_auc:.4f}", flush=True)

    return best_single


def load_method_means():
    """Load per-target mean AUC from existing CSVs."""
    method_means = defaultdict(lambda: defaultdict(lambda: {'auc': [], 'mcc': []}))

    csv_configs = [
        ('results/sp_tuning2_results.csv', 'SPf_e20_f5', 'SP-DiMoE'),
        ('results/moe_30rep_results.csv', 'MoE_V3_ExpertDICS', 'DiMoE-V3'),
    ]

    for path, method_filter, display_name in csv_configs:
        if not os.path.exists(path):
            continue
        with open(path, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['method'] == method_filter:
                    method_means[display_name][row['target']]['auc'].append(float(row['auc']))
                    method_means[display_name][row['target']]['mcc'].append(float(row['mcc']))

    baseline_csvs = [
        'results/baselines_published_30rep_results.csv',
        'results/more_baselines_results.csv',
        'results/mhcpdp_results.csv',
    ]
    for path in baseline_csvs:
        if not os.path.exists(path):
            continue
        with open(path, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                m = row['method']
                method_means[m][row['target']]['auc'].append(float(row['auc']))
                method_means[m][row['target']]['mcc'].append(float(row['mcc']))

    result = {}
    for method in method_means:
        result[method] = {}
        for target in method_means[method]:
            d = method_means[method][target]
            result[method][target] = {'auc': np.mean(d['auc']), 'mcc': np.mean(d['mcc'])}

    return result


def main():
    print("=" * 70)
    print("SP-DiMoE NTR (Negative Transfer Rate) Analysis")
    print("=" * 70)

    print("\n[Step 1] Computing best single-source baselines (10 rep)...", flush=True)
    all_proj = load_all(DATA_DIR)
    best_single = compute_single_source_baselines(all_proj)

    print("\n[Step 2] Loading multi-source method means from CSVs...", flush=True)
    method_means = load_method_means()

    all_targets = sorted(best_single.keys())
    methods_order = [m for m in ['SP-DiMoE', 'DiMoE-V3', 'DSSDPP', 'MHCPDP',
                                  'ThreeSW_MSTL', 'MASTER', 'BurakFilter',
                                  'eCPDP', 'CFPS', 'CORAL', 'DeepCORAL', 'JMMD']
                     if m in method_means]

    print(f"\nMethods found: {methods_order}", flush=True)

    # Per-target detail
    print(f"\n{'Target':<22} {'BestSgl':>8} ", end='')
    for m in methods_order:
        print(f"{m[:8]:>9}", end='')
    print()
    print("-" * (22 + 8 + 9 * len(methods_order)))

    ntr_count = defaultdict(int)
    valid_count = 0

    for target in all_targets:
        bs_auc = best_single[target]['auc']
        print(f"{target:<22} {bs_auc:>8.4f} ", end='')
        valid_count += 1

        for m in methods_order:
            if target in method_means[m]:
                m_auc = method_means[m][target]['auc']
                marker = "x" if m_auc < bs_auc else " "
                print(f"{m_auc:>8.4f}{marker}", end='')
                if m_auc < bs_auc:
                    ntr_count[m] += 1
            else:
                print(f"{'N/A':>9}", end='')
        print()

    # Summary
    print("\n" + "=" * 70)
    print("NTR SUMMARY (lower is better)")
    print("=" * 70)
    print(f"{'Method':<20} {'NTR':>8} {'NegTx':>8} {'Total':>6}")
    print("-" * 44)
    for m in methods_order:
        ntr = ntr_count[m] / valid_count if valid_count > 0 else 0
        print(f"{m:<20} {ntr:>7.1%} {ntr_count[m]:>6}/{valid_count}")

    # Save
    out_csv = 'results/sp_ntr_results.csv'
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['target', 'best_single_auc', 'best_single_source'] +
                   [f'{m}_auc' for m in methods_order] +
                   [f'{m}_neg' for m in methods_order])
        for target in all_targets:
            bs = best_single[target]
            row = [target, f"{bs['auc']:.6f}", bs['best_source']]
            for m in methods_order:
                if target in method_means[m]:
                    row.append(f"{method_means[m][target]['auc']:.6f}")
                else:
                    row.append('')
            for m in methods_order:
                if target in method_means[m]:
                    row.append('1' if method_means[m][target]['auc'] < bs['auc'] else '0')
                else:
                    row.append('')
            w.writerow(row)

    out_csv2 = 'results/sp_ntr_summary.csv'
    with open(out_csv2, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'ntr', 'neg_count', 'total'])
        for m in methods_order:
            ntr = ntr_count[m] / valid_count if valid_count > 0 else 0
            w.writerow([m, f"{ntr:.4f}", ntr_count[m], valid_count])

    print(f"\nSaved → {out_csv}")
    print(f"Saved → {out_csv2}")


if __name__ == "__main__":
    main()
