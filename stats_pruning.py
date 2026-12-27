"""
stats_pruning.py — statistical tests: does the accuracy of DRC (and ARF-3) differ from the original IRF (10 trees)?
  - single-split datasets (PTB-XL and MIT-BIH): McNemar test on predictions for the same test samples
  - 10-fold datasets (UCI, Stress and HF): Wilcoxon test on the accuracy of the ten folds
Usage:  python stats_pruning.py [tau]     (default 0.95)
"""
import sys
import numpy as np
from scipy.stats import binomtest, wilcoxon, chi2
from summarize_pruning import DATASETS, read

TAU = sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else "0.95"
DRC = "drc" if TAU == "0.95" else f"drc_tau{TAU}"


def mcnemar(y, a, b):
    """Exact McNemar (binomial) if the number of disagreements is small, otherwise with continuity correction"""
    ca, cb = a == y, b == y
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    if n01 + n10 == 0:
        return n01, n10, 1.0
    if n01 + n10 < 25:
        return n01, n10, binomtest(n01, n01 + n10, 0.5).pvalue
    return n01, n10, float(chi2.sf((abs(n01 - n10) - 1) ** 2 / (n01 + n10), 1))


def test(res, n, st, v):
    """p-value comparing version v with base (McNemar for a single split, Wilcoxon for 10 folds)"""
    if n == 1:
        y = np.load(f"{res}/feats/{st}.npz")["yte"]
        pb = np.load(f"{res}/prune/base_{st}.npz")["pred"]
        pv = np.load(f"{res}/prune/{v}_{st}.npz")["pred"]
        return "McNemar", *mcnemar(y, pb, pv)
    ab = np.array([read(f"{res}/prune/base_{st}{'' if f == 10 else f'_f{f}'}.txt")[0][0] for f in range(1, 11)])
    av = np.array([read(f"{res}/prune/{v}_{st}{'' if f == 10 else f'_f{f}'}.txt")[0][0] for f in range(1, 11)])
    return "Wilcoxon", float(np.mean(av - ab)), None, 1.0 if np.allclose(ab, av) else wilcoxon(ab, av).pvalue


if __name__ == "__main__":
    for name, res, n in DATASETS:
        for st in ("raw", "prep"):
            for v in (DRC, "arf3"):
                kind, a, b, p = test(res, n, st, v)
                if kind == "McNemar":
                    print(f"{name:8s} {st:4s} base vs {v:12s} McNemar  base-only-correct {a:4d}  {v}-only-correct {b:4d}  p={p:.4g}")
                else:
                    print(f"{name:8s} {st:4s} base vs {v:12s} Wilcoxon diff {a:+.4f}  p={p:.4g}")
