"""
summarize_pruning.py — summary of the pruning experiment: Base (IRF, 10 trees), ARF-3 and DRC on all datasets (mean over folds/repetitions)
Usage:  python summarize_pruning.py
"""
import re, glob
import numpy as np

DATASETS = [("PTB-XL", "results", 1), ("MIT-BIH", "results_mitdb", 1), ("UCI", "results_uci", 10),
            ("Stress", "results_stress", 10), ("HF", "results_heartfail", 10)]
KEYS = ["Stream Accuracy", r"IRF Time \(s\)", r"Memory Mean \(MB\)", r"Memory Peak \(MB\)", "Trees Final", "Trees Mean",
        "Trees Pruned"]


def read(p):
    t = open(p, encoding="utf-8").read()
    out = [float(m.group(1)) if (m := re.search(k + r": ([\d.]+)", t)) else np.nan for k in KEYS]
    fp = re.search(r"First Prune at Sample: (\S+)", t)
    cr = re.search(r"Correlation \(first/last check\): (\S+) / (\S+)", t)
    return out, (fp.group(1) if fp else "-"), (cr.groups() if cr else ("-", "-"))


def collect(res, v, st, n):
    files = (glob.glob(f"{res}/prune/{v}_{st}.txt") + glob.glob(f"{res}/prune/{v}_{st}_r*.txt")) if n == 1 else \
        [f"{res}/prune/{v}_{st}{'' if f == 10 else f'_f{f}'}.txt" for f in range(1, 11)]
    return [read(f) for f in files]


if __name__ == "__main__":
    for name, res, n in DATASETS:
        print(f"\n=== {name}")
        for st in ("raw", "prep"):
            for v in ("base", "arf3", "drc"):
                r = collect(res, v, st, n)
                a = np.array([x[0] for x in r])
                m = np.nanmean(a, axis=0)
                extra = f"  first_prune {[x[1] for x in r][:3]}  corr {r[0][2]}" if v == "drc" else ""
                print(f"  {st:4s} {v:4s} n={len(r):2d}  acc {m[0]:.4f}  time {m[1]:7.2f}s  mem {m[2]:6.3f}/{m[3]:6.3f}MB  "
                      f"trees {m[4]:.1f} (mean {m[5]:.2f}, pruned {m[6]:.1f}){extra}")
