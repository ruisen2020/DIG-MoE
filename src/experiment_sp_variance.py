"""表示方差 vs freeze epoch：测共享编码器表示的跨种子方差塌缩。

复用 experiment_sp_tuning2.py 的训练骨架。对每个 freeze epoch、N 个种子，
提取目标项目编码 f_theta(x)，算跨种子方差，配对该 freeze 的平均 AUC。

放置位置：~/Downloads/sp_dimoe_full_package/  （和其他 experiment_sp_*.py 同级）

Usage:
  python3 experiment_sp_variance.py --repeats 10
  # 快速验证趋势： --repeats 5 --freezes 1,5,20
"""
from __future__ import annotations
import argparse, csv, os, time
from collections import defaultdict
import warnings
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

os.environ['OMP_NUM_THREADS'] = '1'
torch.set_num_threads(1)

# --- 直接复用 tuning2 里的组件 ---
from experiment_sp_tuning2 import (
    PAPER_PROJECT_GROUPS, load_all, smote, dics_auc,
    SharedPrivateModel, train_shared_private, evaluate,
)


def extract_shared(model, X):
    """编码器输出 f_theta(x)，形状 (n_samples, hid)。"""
    model.eval()
    with torch.no_grad():
        return model.shared(torch.tensor(X, dtype=torch.float32)).numpy()


def run_one(group_data, target_name, in_d, seed, freeze_after, epochs=20):
    """训练一个 SP 模型，返回 (目标编码 Z[n,hid], 该次AUC)。"""
    torch.manual_seed(seed * 1009 + sum(ord(c) for c in target_name))
    rng = np.random.RandomState(seed * 1009 + sum(ord(c) for c in target_name))

    allX = np.vstack([X for X, _ in group_data.values()])
    sc = MinMaxScaler().fit(allX)
    scaled = {n: (sc.transform(X), y) for n, (X, y) in group_data.items()}
    balanced = {n: smote(X, y, rng) for n, (X, y) in scaled.items()}

    tX, ty = scaled[target_name]
    source_names = [n for n in group_data if n != target_name]
    clusters = [balanced[s] for s in source_names]
    valid = [(cx, cy) for cx, cy in clusters if len(cx) >= 8]
    if not valid:
        return None, None

    dis_w = [max(0.05, 1.0 - 2 * abs(dics_auc(cx, tX, rng) - 0.5)) for cx, cy in valid]
    model = SharedPrivateModel(in_d, len(valid), hid=128, private_hid=64)
    train_shared_private(model, valid, dis_w, epochs=epochs, freeze_after=freeze_after)

    # 提取目标编码（所有种子用同一份 tX，sample 维严格对齐）
    Z = extract_shared(model, tX)  # (n_samples, 128)

    # 顺便算该次 AUC（DIS 加权混合）
    model.eval()
    tgt_T = torch.tensor(tX, dtype=torch.float32)
    preds = []
    with torch.no_grad():
        for i in range(len(valid)):
            preds.append(model.forward_expert(tgt_T, i).numpy())
    ws = np.array(dis_w, dtype=np.float32); ws = ws / ws.sum()
    scores = (np.stack(preds, 0) * ws[:, None]).sum(0)
    try: auc = roc_auc_score(ty, scores)
    except: auc = 0.5
    return Z, auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/paper25")
    ap.add_argument("--repeats", type=int, default=10, help="跨种子数 N")
    ap.add_argument("--freezes", default="1,2,3,5,8,12,16,20")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out", default="results/sp_variance_results.csv")
    ap.add_argument("--summary", default="results/sp_variance_summary.csv")
    args = ap.parse_args()

    freezes = [int(x) for x in args.freezes.split(",")]
    all_proj = load_all(args.data_dir)
    print(f"[main] loaded {len(all_proj)} projects, freezes={freezes}, N={args.repeats}", flush=True)

    groups = {}
    for ds, names in PAPER_PROJECT_GROUPS.items():
        av = [n for n in names if n in all_proj]
        if len(av) >= 2: groups[ds] = av

    # 逐 freeze、逐目标项目、逐种子收集编码与 AUC
    rows = []                       # 明细： F, dataset, target, var, mean_auc
    t0 = time.time()
    for F in freezes:
        for ds, names in groups.items():
            group_data = {n: all_proj[n] for n in names}
            in_d = group_data[names[0]][0].shape[1]
            for target in names:
                Zs, aucs = [], []
                for seed in range(1, args.repeats + 1):
                    Z, auc = run_one(group_data, target, in_d, seed, F, args.epochs)
                    if Z is None: continue
                    Zs.append(Z); aucs.append(auc)
                if len(Zs) < 2: continue
                Zstack = np.stack(Zs, 0)            # (N, n_samples, hid)
                # 跨种子方差：对每个(sample,dim)求 seed 维方差，再平均
                var = float(np.var(Zstack, axis=0).mean())
                rows.append({"freeze": F, "dataset": ds, "target": target,
                             "rep_var": var, "mean_auc": float(np.mean(aucs)),
                             "n_seed": len(Zs)})
                print(f"  F={F:>2} {ds}/{target}: var={var:.5f} auc={np.mean(aucs):.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["freeze","dataset","target","rep_var","mean_auc","n_seed"])
        w.writeheader(); w.writerows(rows)
    print(f"[main] detail -> {args.out}", flush=True)

    # 汇总：每个 freeze 对所有(目标项目)取平均
    agg = defaultdict(lambda: {"var": [], "auc": []})
    for r in rows:
        agg[r["freeze"]]["var"].append(r["rep_var"])
        agg[r["freeze"]]["auc"].append(r["mean_auc"])
    with open(args.summary, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["freeze","mean_rep_var","mean_auc","n"])
        for F in freezes:
            if F not in agg: continue
            v = agg[F]
            w.writerow([F, f"{np.mean(v['var']):.6f}", f"{np.mean(v['auc']):.4f}", len(v['var'])])
    print(f"[main] summary -> {args.summary}", flush=True)

    print("\n" + "="*56)
    print(f"{'freeze':>6} {'mean_rep_var':>14} {'mean_auc':>10} {'n':>4}")
    print("-"*56)
    for F in freezes:
        if F not in agg: continue
        v = agg[F]
        print(f"{F:>6} {np.mean(v['var']):>14.6f} {np.mean(v['auc']):>10.4f} {len(v['var']):>4}")
    print(f"\nDone in {(time.time()-t0)/60:.1f}m")


if __name__ == "__main__":
    main()
