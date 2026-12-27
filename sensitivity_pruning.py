"""
sensitivity_pruning.py — sensitivity analysis of the DRC correlation threshold (tau = 0.90, 0.95 and 0.99); all results are reported
Usage:  python sensitivity_pruning.py
"""
import numpy as np
from summarize_pruning import DATASETS, collect

VARIANTS = [("base", "Base"), ("drc_tau0.9", "0.90"), ("drc", "0.95"), ("drc_tau0.99", "0.99")]


def table():
    out = {}
    for name, res, n in DATASETS:
        for st in ("raw", "prep"):
            for v, _ in VARIANTS:
                r = collect(res, v, st, n)
                out[(name, st, v)] = np.nanmean(np.array([x[0] for x in r]), axis=0)
    return out


if __name__ == "__main__":
    T = table()
    for name, _, _ in DATASETS:
        for st in ("raw", "prep"):
            print(f"{name:8s} {st:4s} | " + " | ".join(
                f"{lab}: acc {T[(name, st, v)][0]:.4f} t {T[(name, st, v)][1]:6.2f} mem {T[(name, st, v)][2]:6.3f} "
                f"trees {T[(name, st, v)][5]:.2f}" for v, lab in VARIANTS))
