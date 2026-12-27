"""
select_min_trees.py — selects the minimum number of trees (min_models) for DRC using training data only (test data untouched):
Each option runs test-then-train on the training-data features (DS1 in MIT-BIH), and its accuracy is compared with the original forest (10 trees).
Selection rule (fixed before running): the smallest min_models whose training accuracy stays within 0.1 percentage points of the original.
Usage:  python select_min_trees.py <dataset> <stage>      Example: python select_min_trees.py mitdb prep
"""
import sys, time
import numpy as np
from river import forest
from prune_arf import DRCPrunedARF

DS, ST = sys.argv[1], sys.argv[2]
RES = "results" if DS == "raw" else f"results_{DS}"
d = np.load(f"{RES}/feats/{ST}.npz")
F, y = d["Ftr"], d["ytr"]
mu, sd = F.mean(0), F.std(0) + 1e-6
D = [{i: float(v) for i, v in enumerate(r)} for r in (F - mu) / sd]


def preq(model):
    t0, ok = time.perf_counter(), 0
    for x, yy in zip(D, y):
        ok += model.predict_one(x) == int(yy)
        model.learn_one(x, int(yy))
    return ok / len(y), time.perf_counter() - t0, len(model)


res = {"base": preq(forest.ARFClassifier(n_models=10, seed=42))}
for m in (3, 5, 7):
    res[m] = preq(DRCPrunedARF(n_models=10, seed=42, min_models=m))
b = res["base"][0]
print(f"{DS} {ST} (training data only, test-then-train)")
for k, (a, t, n) in res.items():
    print(f"  {'original' if k == 'base' else f'DRC min={k}':12s} acc {a:.4f} ({(a - b) * 100:+.2f} pts)  time {t:6.1f}s  trees {n}")
ok = [m for m in (3, 5, 7) if b - res[m][0] <= 0.001]
print("  chosen min_models:", ok[0] if ok else "none within 0.1 pts")
