"""SP-DiMoE Gradient Conflict Analysis (RQ8).

Compares gradient conflicts in two scenarios:
1. Pooled model: single model trained on merged multi-source data (old approach)
2. SP shared phase: SP-DiMoE's shared encoder during first 5 epochs (multi-task)

For each, computes per-source gradients w.r.t. shared layers and measures
pairwise cosine similarity. Tracks conflict rate (cos<0) over training.

SP trains shared encoder with per-source private heads → gradients through
shared layers still exist but are mediated by separate heads, reducing conflict.

Usage:
  python3 experiment_sp_gradient.py
"""
import csv, json, os, warnings
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
from itertools import combinations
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


def pairwise_cosine(grads):
    n = len(grads)
    if n < 2:
        return [], 0.0
    cosines = []
    for i, j in combinations(range(n), 2):
        cos = torch.nn.functional.cosine_similarity(
            grads[i].unsqueeze(0), grads[j].unsqueeze(0)).item()
        cosines.append(cos)
    conflict_rate = sum(1 for c in cosines if c < 0) / len(cosines)
    return cosines, conflict_rate


class PooledModel(nn.Module):
    def __init__(self, in_d, hid=128, dr=0.2):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_d, hid), nn.ReLU(), nn.Dropout(dr),
            nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(dr))
        self.head = nn.Sequential(nn.Linear(hid, 1), nn.Sigmoid())

    def forward(self, x):
        return self.head(self.shared(x)).squeeze(-1)


class SPModel(nn.Module):
    def __init__(self, in_d, n_experts, hid=128, private_hid=64, dr=0.2):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_d, hid), nn.ReLU(), nn.Dropout(dr),
            nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(dr))
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hid, private_hid), nn.ReLU(), nn.Dropout(dr),
                nn.Linear(private_hid, 1), nn.Sigmoid())
            for _ in range(n_experts)])

    def forward_expert(self, x, idx):
        return self.heads[idx](self.shared(x)).squeeze(-1)


def get_shared_grads(model, shared_params):
    g = []
    for p in shared_params:
        if p.grad is not None:
            g.append(p.grad.detach().clone().flatten())
    return torch.cat(g) if g else None


def run_pooled_gradient_analysis(source_data, in_d, n_epochs=20, bs=64):
    """Pooled model: single head, merged sources. Measure per-source gradient conflicts."""
    torch.manual_seed(42)
    model = PooledModel(in_d)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    bce = nn.BCELoss()

    all_sX = torch.cat([sd[0] for sd in source_data.values()])
    all_sy = torch.cat([sd[1] for sd in source_data.values()])
    n_train = len(all_sX)
    source_names = list(source_data.keys())

    history = []
    for epoch in range(n_epochs):
        perm = torch.randperm(n_train)
        n_steps = max(1, n_train // bs)
        epoch_cosines, epoch_conflicts = [], []

        for step in range(n_steps):
            idx = perm[step * bs: (step + 1) * bs]
            bX, by = all_sX[idx], all_sy[idx]
            model.train()
            opt.zero_grad()
            pred = model(bX)
            loss = bce(pred, by)
            loss.backward()
            opt.step()

            if step % 5 == 0:
                model.eval()
                grads = []
                for sn in source_names:
                    sx_t, sy_t = source_data[sn]
                    si = torch.randperm(len(sx_t))[:min(bs, len(sx_t))]
                    model.zero_grad()
                    pred = model(sx_t[si])
                    loss = bce(pred, sy_t[si])
                    loss.backward()
                    g = get_shared_grads(model, model.shared.parameters())
                    if g is not None:
                        grads.append(g)
                    model.zero_grad()

                cosines, cr = pairwise_cosine(grads)
                epoch_cosines.extend(cosines)
                epoch_conflicts.append(cr)
                model.train()

        mean_cos = np.mean(epoch_cosines) if epoch_cosines else 0
        mean_cr = np.mean(epoch_conflicts) if epoch_conflicts else 0
        history.append({'epoch': epoch, 'mean_cosine': mean_cos, 'conflict_rate': mean_cr})

    return history


def run_sp_gradient_analysis(source_data, in_d, n_epochs=20, bs=64, freeze_after=5):
    """SP model: shared encoder + private heads. Measure per-source gradient conflicts on shared."""
    source_names = list(source_data.keys())
    n_experts = len(source_names)

    torch.manual_seed(42)
    model = SPModel(in_d, n_experts)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    bce = nn.BCELoss()

    history = []
    for epoch in range(n_epochs):
        if freeze_after > 0 and epoch == freeze_after:
            for p in model.shared.parameters():
                p.requires_grad = False
            opt = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

        epoch_cosines, epoch_conflicts = [], []

        for expert_idx, sn in enumerate(source_names):
            sx_t, sy_t = source_data[sn]
            perm = torch.randperm(len(sx_t))
            n_steps = max(1, len(sx_t) // bs)

            for step in range(n_steps):
                idx = perm[step * bs: (step + 1) * bs]
                bX, by = sx_t[idx], sy_t[idx]
                model.train()
                opt.zero_grad()
                pred = model.forward_expert(bX, expert_idx)
                loss = bce(pred, by)
                loss.backward()
                opt.step()

        if epoch < freeze_after or freeze_after == 0:
            model.eval()
            grads = []
            for expert_idx, sn in enumerate(source_names):
                sx_t, sy_t = source_data[sn]
                si = torch.randperm(len(sx_t))[:min(bs, len(sx_t))]
                model.zero_grad()
                pred = model.forward_expert(sx_t[si], expert_idx)
                loss = bce(pred, sy_t[si])
                loss.backward()
                g = get_shared_grads(model, model.shared.parameters())
                if g is not None:
                    grads.append(g)
                model.zero_grad()

            cosines, cr = pairwise_cosine(grads)
            epoch_cosines.extend(cosines)
            epoch_conflicts.append(cr)

        mean_cos = np.mean(epoch_cosines) if epoch_cosines else 0
        mean_cr = np.mean(epoch_conflicts) if epoch_conflicts else 0
        frozen = epoch >= freeze_after and freeze_after > 0
        history.append({'epoch': epoch, 'mean_cosine': mean_cos,
                       'conflict_rate': mean_cr, 'frozen': frozen})

    return history


def main():
    print("=" * 70)
    print("SP-DiMoE GRADIENT CONFLICT ANALYSIS (RQ8)")
    print("=" * 70)
    print("Comparing gradient conflicts: Pooled vs SP shared encoder")

    all_proj = load_all(DATA_DIR)
    all_results = {}

    for ds, names in PAPER_PROJECT_GROUPS.items():
        avail = [n for n in names if n in all_proj]
        if len(avail) < 3:
            continue

        print(f"\n{'='*60}")
        print(f"{ds} ({len(avail)} projects, target={avail[0]})")
        print(f"{'='*60}")

        allX = np.vstack([all_proj[n][0] for n in avail])
        sc = MinMaxScaler().fit(allX)
        scaled = {n: (sc.transform(all_proj[n][0]), all_proj[n][1]) for n in avail}

        rng = np.random.RandomState(42)
        balanced = {n: smote(X, y, rng) for n, (X, y) in scaled.items()}

        source_names = avail[1:]
        in_d = all_proj[avail[0]][0].shape[1]

        source_data = {}
        for sn in source_names:
            sx, sy = balanced[sn]
            source_data[sn] = (
                torch.tensor(sx, dtype=torch.float32),
                torch.tensor(sy, dtype=torch.float32))

        print(f"\n  --- Pooled model ---")
        h_pooled = run_pooled_gradient_analysis(source_data, in_d)
        for h in h_pooled:
            if h['epoch'] % 5 == 0:
                print(f"    Epoch {h['epoch']:>2}: cos={h['mean_cosine']:+.4f} conflict={h['conflict_rate']:.1%}")

        print(f"\n  --- SP model (freeze@5) ---")
        h_sp = run_sp_gradient_analysis(source_data, in_d, freeze_after=5)
        for h in h_sp:
            if h['epoch'] % 5 == 0 or h['epoch'] == 4:
                tag = " [FROZEN]" if h.get('frozen', False) else ""
                print(f"    Epoch {h['epoch']:>2}: cos={h['mean_cosine']:+.4f} conflict={h['conflict_rate']:.1%}{tag}")

        all_results[ds] = {
            'target': avail[0],
            'sources': source_names,
            'pooled': h_pooled,
            'sp': h_sp,
        }

    # Summary
    print("\n" + "=" * 70)
    print("GRADIENT CONFLICT COMPARISON SUMMARY")
    print("=" * 70)
    print(f"{'Dataset':<15} {'#Src':>5} │ {'Pooled CR':>10} {'Pooled cos':>11} │ {'SP CR(e0-4)':>12} {'SP cos(e0-4)':>13}")
    print("-" * 75)

    summary_rows = []
    for ds, data in all_results.items():
        n_src = len(data['sources'])
        pooled_cr = np.mean([h['conflict_rate'] for h in data['pooled']])
        pooled_cos = np.mean([h['mean_cosine'] for h in data['pooled']])
        sp_shared = [h for h in data['sp'] if not h.get('frozen', False)]
        sp_cr = np.mean([h['conflict_rate'] for h in sp_shared]) if sp_shared else 0
        sp_cos = np.mean([h['mean_cosine'] for h in sp_shared]) if sp_shared else 0
        print(f"{ds:<15} {n_src:>5} │ {pooled_cr:>10.1%} {pooled_cos:>+11.4f} │ {sp_cr:>12.1%} {sp_cos:>+13.4f}")
        summary_rows.append({
            'dataset': ds, 'n_sources': n_src,
            'pooled_conflict_rate': pooled_cr, 'pooled_mean_cosine': pooled_cos,
            'sp_conflict_rate': sp_cr, 'sp_mean_cosine': sp_cos
        })

    avg_pcr = np.mean([r['pooled_conflict_rate'] for r in summary_rows])
    avg_pcos = np.mean([r['pooled_mean_cosine'] for r in summary_rows])
    avg_scr = np.mean([r['sp_conflict_rate'] for r in summary_rows])
    avg_scos = np.mean([r['sp_mean_cosine'] for r in summary_rows])
    print(f"{'AVERAGE':<15} {'':>5} │ {avg_pcr:>10.1%} {avg_pcos:>+11.4f} │ {avg_scr:>12.1%} {avg_scos:>+13.4f}")

    # Save
    out_json = 'results/sp_gradient_conflict_results.json'
    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    save_data = {}
    for ds, data in all_results.items():
        save_data[ds] = {
            'target': data['target'],
            'sources': data['sources'],
            'pooled': data['pooled'],
            'sp': data['sp']
        }
    with open(out_json, 'w') as f:
        json.dump(save_data, f, indent=2)

    out_csv = 'results/sp_gradient_summary.csv'
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)

    print(f"\nSaved → {out_json}")
    print(f"Saved → {out_csv}")


if __name__ == "__main__":
    main()
