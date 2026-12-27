"""
data_prep_raw.py
-----------------
Reads the raw PTB-XL signals without any preprocessing and saves:
  raw_signals.npy : raw signals (N, 1000, 12)
  raw_labels.npy  : 0 = healthy (NORM only), 1 = not healthy (any disease)
  raw_amb.npy     : True if the record is ambiguous (NORM together with a disease)
  raw_folds.npy   : official fold number (1..10)

Usage (run once; takes 15-40 minutes and needs about 1.5 GB of disk space):
    python data_prep_raw.py
"""

import os
import ast
import numpy as np
import pandas as pd
import wfdb

DATA_PATH = "./"
SAMPLING_RATE = 100


def classes_of(codes, agg):
    out = set()
    for c in codes:
        if c in agg.index:
            cl = agg.loc[c].diagnostic_class
            if isinstance(cl, str):
                out.add(cl)
    return out


def main():
    print("Loading the metadata table...")
    db = pd.read_csv(os.path.join(DATA_PATH, "ptbxl_database.csv"), index_col="ecg_id")
    db.scp_codes = db.scp_codes.apply(ast.literal_eval)

    agg = pd.read_csv(os.path.join(DATA_PATH, "scp_statements.csv"), index_col=0)
    agg = agg[agg.diagnostic == 1]

    db["classes"] = db.scp_codes.apply(lambda codes: classes_of(codes, agg))
    db = db[db.classes.apply(len) > 0].sort_index()

    y = np.array([0 if cl == {"NORM"} else 1 for cl in db.classes], dtype=np.int64)
    amb = np.array([("NORM" in cl and len(cl) > 1) for cl in db.classes], dtype=bool)
    folds = db.strat_fold.values.astype(np.int64)
    files = db.filename_lr.values if SAMPLING_RATE == 100 else db.filename_hr.values

    n = len(db)
    print(f"Reading {n} raw ECG signals... this may take a while.")
    X = np.zeros((n, 1000, 12), dtype=np.float32)
    ok = np.zeros(n, dtype=bool)

    for i, fname in enumerate(files):
        try:
            sig, _ = wfdb.rdsamp(os.path.join(DATA_PATH, fname))
            if sig.shape == (1000, 12):
                X[i] = sig
                ok[i] = True
        except Exception:
            pass
        if (i + 1) % 2000 == 0:
            print(f"  read {i + 1} / {n}")

    X, y, amb, folds = X[ok], y[ok], amb[ok], folds[ok]

    np.save("raw_signals.npy", X)
    np.save("raw_labels.npy", y)
    np.save("raw_amb.npy", amb)
    np.save("raw_folds.npy", folds)

    print(f"Saved: {len(y)} samples | healthy: {int((y == 0).sum())} | not healthy: {int((y == 1).sum())} | ambiguous: {int(amb.sum())}")


if __name__ == "__main__":
    main()
