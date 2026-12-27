"""
data_prep_tabular.py
---------------------
Prepares Stress-Lysis and Heart Failure in the same format as the other datasets (used by run_exp.py).
Format: X (N, n_features, 1), y, folds (1..10, stratified random assignment, seed 42)

Usage:
    python data_prep_tabular.py stress
    python data_prep_tabular.py heartfail
"""
import sys, glob, os
import numpy as np
import pandas as pd

which = sys.argv[1]

if which == "stress":
    # Stress-Lysis: 0 = low stress, 1 = medium or high stress
    d = pd.read_csv("stress/Stress-Lysis.csv")
    n0 = len(d); d = d.drop_duplicates()
    print(f"Stress-Lysis: {n0} rows | duplicates removed: {n0 - len(d)}")
    y = (d.Stress_Level > 0).astype(np.int64).values
    X = d.drop(columns="Stress_Level").values.astype(np.float32)
elif which == "heartfail":
    # Heart Failure Prediction: 0 = healthy, 1 = heart disease. Cholesterol = 0 or blood pressure = 0 is medically impossible -> missing value
    d = pd.read_csv("heartfail/heart.csv")
    n0 = len(d); d = d.drop_duplicates()
    print(f"Heart Failure: {n0} rows | duplicates removed: {n0 - len(d)} | cholesterol=0: {(d.Cholesterol == 0).sum()} "
          f"| blood pressure=0: {(d.RestingBP == 0).sum()} (set as missing; filled with the training median)")
    d = d.replace({"Cholesterol": {0: np.nan}, "RestingBP": {0: np.nan}})
    cats = {"Sex": ["F", "M"], "ChestPainType": ["TA", "ATA", "NAP", "ASY"], "RestingECG": ["Normal", "ST", "LVH"],
            "ExerciseAngina": ["N", "Y"], "ST_Slope": ["Up", "Flat", "Down"]}
    for c, vals in cats.items():                                  # numeric coding of text columns (as in UCI)
        d[c] = d[c].map({v: i for i, v in enumerate(vals)})
    y = d.HeartDisease.astype(np.int64).values
    X = d.drop(columns="HeartDisease").values.astype(np.float32)
else:
    sys.exit("dataset must be stress or heartfail")

rng = np.random.default_rng(42)
p = rng.permutation(len(y))
X, y = X[p], y[p]
folds = np.zeros(len(y), dtype=np.int64)
for c in (0, 1):
    idx = np.where(y == c)[0]
    folds[idx] = np.arange(len(idx)) % 10 + 1

np.save(f"{which}_signals.npy", X[:, :, None])
np.save(f"{which}_labels.npy", y)
np.save(f"{which}_folds.npy", folds)
print(f"{len(y)} records | {X.shape[1]} features | class 1 = {y.mean() * 100:.1f}%")
