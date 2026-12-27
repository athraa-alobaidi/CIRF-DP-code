"""
data_prep_mitdb.py
-------------------
Downloads the MIT-BIH Arrhythmia Database from PhysioNet and segments it into beats in the same format as raw PTB-XL:
  mitdb_signals.npy : raw beats (N, 360, 2) = one second around the R peak (0.4 s before + 0.6 s after), 2 leads, 360 Hz, mV
  mitdb_labels.npy  : 0 = normal beat (AAMI N), 1 = abnormal (AAMI S + V + F)
  mitdb_folds.npy   : patient-wise split (inter-patient, de Chazal 2004):
                        DS1 (22 records) -> folds 1..9 (training 1-8, validation 9)
                        DS2 (22 records) -> fold 10 (streaming test; patients never seen by the model)
  Paced records (102, 104, 107, 217) are excluded following the AAMI standard.
  Test beats are kept in time order within each record (natural stream).

Usage (run once):
    python data_prep_mitdb.py
"""
import os
import numpy as np
import wfdb

DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
AAMI = {**{s: 0 for s in "NLRej"}, **{s: 1 for s in "AaJSVEF"}}    # Q (unclassifiable) excluded
PRE, POST = 144, 216                                                 # 0.4 s before R and 0.6 s after

if not os.path.exists("mitdb/100.dat"):
    print("Downloading MIT-BIH from PhysioNet...")
    wfdb.dl_database("mitdb", "mitdb")

X, y, folds = [], [], []
rng = np.random.default_rng(42)
for rec in DS1 + DS2:
    sig = wfdb.rdrecord(f"mitdb/{rec}").p_signal.astype(np.float32)   # (650000, 2)
    ann = wfdb.rdann(f"mitdb/{rec}", "atr")
    n0 = len(y)
    for s, sym in zip(ann.sample, ann.symbol):
        if sym in AAMI and PRE <= s < len(sig) - POST:
            X.append(sig[s - PRE:s + POST])
            y.append(AAMI[sym])
    n = len(y) - n0
    folds += [10] * n if rec in DS2 else list(rng.integers(1, 10, n))
    print(f"  {rec}: {n} beats")

X, y, folds = np.stack(X), np.array(y, dtype=np.int64), np.array(folds, dtype=np.int64)
np.save("mitdb_signals.npy", X)
np.save("mitdb_labels.npy", y)
np.save("mitdb_folds.npy", folds)
for name, m in (("train+validation (DS1)", folds <= 9), ("test (DS2)", folds == 10)):
    print(f"{name}: {m.sum()} beats | normal {(y[m] == 0).sum()} | abnormal {(y[m] == 1).sum()}")
