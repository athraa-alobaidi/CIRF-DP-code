"""
stats_pruning.py — اختبارات إحصائية: هل دقة DRC (والـ ARF-3) تختلف عن الـ IRF الأصلي (10 أشجار)؟
  - داتا التقسيم الواحد (PTB-XL و MIT-BIH): اختبار McNemar على تنبؤات نفس عينات الاختبار
  - داتا الـ 10 طيات (UCI و Stress و HF): اختبار Wilcoxon على دقة الطيات العشر
التشغيل:  python stats_pruning.py [tau]     (الافتراضي 0.95)
"""
import sys
import numpy as np
from scipy.stats import binomtest, wilcoxon, chi2
from summarize_pruning import DATASETS, read

TAU = sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else "0.95"
DRC = "drc" if TAU == "0.95" else f"drc_tau{TAU}"


def mcnemar(y, a, b):
    """McNemar الدقيق (binomial) إذا عدد الاختلافات قليل، وإلا بتصحيح الاستمرارية"""
    ca, cb = a == y, b == y
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    if n01 + n10 == 0:
        return n01, n10, 1.0
    if n01 + n10 < 25:
        return n01, n10, binomtest(n01, n01 + n10, 0.5).pvalue
    return n01, n10, float(chi2.sf((abs(n01 - n10) - 1) ** 2 / (n01 + n10), 1))


def test(res, n, st, v):
    """p-value لمقارنة النسخة v ويه base (McNemar للتقسيم الواحد، Wilcoxon للـ 10 طيات)"""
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
