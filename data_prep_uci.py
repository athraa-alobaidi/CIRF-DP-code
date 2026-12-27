"""
data_prep_uci.py
-----------------
Converts UCI Heart Disease (920 patients from 4 hospitals: Cleveland, Hungary, Switzerland, VA Long Beach)
to the same format as PTB-XL and MIT-BIH so that the same models and code (run_exp.py) can run on it:
  uci_signals.npy : (N, 13, 1)  the 13 clinical features treated as a "signal" of length 13 with one channel
  uci_labels.npy  : 0 = healthy (num = 0), 1 = heart disease (num = 1..4)
  uci_folds.npy   : random label-stratified folds 1..10 (each record = a different patient -> no leakage)
Missing values ('?') stay NaN; run_exp.py fills them with the median of the training data only, to avoid leakage.

Usage (after downloading the processed.*.data files into the uci/ folder):
    python data_prep_uci.py              # all 920 patients -> uci_*.npy     (DATASET=uci)
    python data_prep_uci.py cleveland    # Cleveland only (303) -> uci_cl_*.npy (DATASET=uci_cl)
"""
import sys
import numpy as np

SUBSET = sys.argv[1] if len(sys.argv) > 1 else "all"
SITES = ("cleveland",) if SUBSET == "cleveland" else ("cleveland", "hungarian", "switzerland", "va")
OUT = "uci_cl" if SUBSET == "cleveland" else "uci"
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
rows = []
for site in SITES:
    for line in open(f"uci/processed.{site}.data"):
        v = line.strip().split(",")
        if len(v) == 14:
            rows.append([np.nan if t == "?" else float(t) for t in v])
D = np.array(rows, dtype=np.float32)
X, y = D[:, :13], (D[:, 13] > 0).astype(np.int64)
print(f"{len(y)} patients | healthy {(y == 0).sum()} | disease {(y == 1).sum()}")
print("Missing values per column:", {c: int(n) for c, n in zip(COLS, np.isnan(X).sum(0)) if n})

# fixed random order, then 10 label-stratified folds
rng = np.random.default_rng(42)
p = rng.permutation(len(y))
X, y = X[p], y[p]
folds = np.zeros(len(y), dtype=np.int64)
for c in (0, 1):
    idx = np.where(y == c)[0]
    folds[idx] = np.arange(len(idx)) % 10 + 1

# missing values stay NaN here; run_exp.py fills them with the training-fold median in each run (no leakage)
np.save(f"{OUT}_signals.npy", X[:, :, None].astype(np.float32))
np.save(f"{OUT}_labels.npy", y)
np.save(f"{OUT}_folds.npy", folds)
for name, m in (("train", folds <= 8), ("validation", folds == 9), ("test", folds == 10)):
    print(f"{name}: {m.sum()} patients | heart disease {y[m].mean() * 100:.1f}%")
