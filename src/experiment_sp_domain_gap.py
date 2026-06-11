"""源-目标 domain gap vs freeze epoch：测久训如何把编码器拉向源域、损害目标迁移。

复用 experiment_sp_tuning2.py 的训练骨架。对每个 freeze epoch、N 个种子，
在编码空间用域判别器测"源域表示 vs 目标域表示"的可分性（domain gap）：
  gap 越高 = 源/目标编码越可分 = 编码器越偏向源域 = 迁移越差。
理论预期：久训(F大) → gap 增大；甜点(F=5) → gap 较小且 AUC 最高。

放置位置：~/Downloads/sp_dimoe_full_package/  （和其他 experiment_sp_*.py 同级）

Usage:
  python3 experiment_sp_domain_gap.py --repeats 10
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

# --- 直接复用 tuning2 里的组件（含域判别器 dics_auc）---
from experiment_sp_tuning2 import (
    PAPER_PROJECT_GROUPS, load_all, smote, dics_auc,
    SharedPrivateModel, train_shared_private,
)


def extract_shared(model, X):
    """编码器输出 f_theta(x)，形状 (n_samples, hid)。"""
    model.eval()
    with torch.no_grad():
        return model.shared(torch.tensor(X, dtype=torch.float32)).numpy()


def run_one(group_data, target_name, in_d, seed, freeze_after, epochs=20):
    """训练一个 SP 模型，返回 (编码空间的源-目标 domain gap, 该次AUC)。

    domain gap = 各源域编码 vs 目标域编码的域判别器 AUC 的平均。
      ~0.5 表示源/目标编码不可分（gap 小，迁移好）；
      ~1.0 表示完全可分（gap 大，编码器偏向源域，迁移差）。
    """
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

    # --- 在编码空间测 domain gap ---
    Zt = extract_shared(model, tX)                       # 目标域编码
    gaps = []
    for cx, cy in valid:
        Zs = extract_shared(model, cx)                   # 源域编码
        # 在编码空间用域判别器：源编码(label 0) vs 目标编码(label 1) 的可分性
        g = dics_auc(Zs, Zt, rng)                        # 0.5=不可分, 1.0=完全可分
        gaps.append(g)
    domain_gap = float(np.mean(gaps))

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
    return domain_gap, auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/paper25")
    ap.add_argument("--repeats", type=int, default=10, help="跨种子数 N（结果对种子取平均）")
    ap.add_argument("--freezes", default="1,2,3,5,8,12,16,20")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out", default="results/sp_domain_gap_results.csv")
    ap.add_argument("--summary", default="results/sp_domain_gap_summary.csv")
    args = ap.parse_args()

    freezes = [int(x) for x in args.freezes.split(",")]
    all_proj = load_all(args.data_dir)
    print(f"[main] loaded {len(all_proj)} projects, freezes={freezes}, N={args.repeats}", flush=True)

    groups = {}
    for ds, names in PAPER_PROJECT_GROUPS.items():
        av = [n for n in names if n in all_proj]
        if len(av) >= 2: groups[ds] = av

    rows = []   # 明细： F, dataset, target, domain_gap, mean_auc
    fieldnames = ["freeze","dataset","target","domain_gap","mean_auc","n_seed"]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    def write_summary(rows_so_far):
        agg = defaultdict(lambda: {"gap": [], "auc": []})
        for r in rows_so_far:
            agg[r["freeze"]]["gap"].append(r["domain_gap"])
            agg[r["freeze"]]["auc"].append(r["mean_auc"])
        with open(args.summary, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["freeze","mean_domain_gap","mean_auc","n"])
            for F in freezes:
                if F not in agg: continue
                v = agg[F]
                w.writerow([F, f"{np.mean(v['gap']):.4f}", f"{np.mean(v['auc']):.4f}", len(v['gap'])])

    t0 = time.time()
    for F in freezes:
        for ds, names in groups.items():
            group_data = {n: all_proj[n] for n in names}
            in_d = group_data[names[0]][0].shape[1]
            for target in names:
                gaps, aucs = [], []
                for seed in range(1, args.repeats + 1):
                    g, auc = run_one(group_data, target, in_d, seed, F, args.epochs)
                    if g is None: continue
                    gaps.append(g); aucs.append(auc)
                if len(gaps) < 1: continue
                row = {"freeze": F, "dataset": ds, "target": target,
                       "domain_gap": float(np.mean(gaps)),
                       "mean_auc": float(np.mean(aucs)), "n_seed": len(gaps)}
                rows.append(row)
                with open(args.out, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=fieldnames).writerow(row)
                print(f"  F={F:>2} {ds}/{target}: gap={np.mean(gaps):.4f} auc={np.mean(aucs):.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        write_summary(rows)

    print(f"[main] detail -> {args.out}", flush=True)

    write_summary(rows)
    print(f"[main] summary -> {args.summary}", flush=True)

    agg = defaultdict(lambda: {"gap": [], "auc": []})
    for r in rows:
        agg[r["freeze"]]["gap"].append(r["domain_gap"])
        agg[r["freeze"]]["auc"].append(r["mean_auc"])
    print("\n" + "="*56)
    print(f"{'freeze':>6} {'mean_domain_gap':>16} {'mean_auc':>10} {'n':>4}")
    print("-"*56)
    for F in freezes:
        if F not in agg: continue
        v = agg[F]
        print(f"{F:>6} {np.mean(v['gap']):>16.4f} {np.mean(v['auc']):>10.4f} {len(v['gap']):>4}")
    print(f"\nDone in {(time.time()-t0)/60:.1f}m")
    print("预期：久训(F大) gap 增大；甜点(F=5) gap 较小且 AUC 最高。")


if __name__ == "__main__":
    main()
