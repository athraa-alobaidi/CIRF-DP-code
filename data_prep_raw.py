"""
data_prep_raw.py
-----------------
يقرأ إشارات PTB-XL الخام بدون أي معالجة، ويحفظ:
  raw_signals.npy : الإشارات الخام (N, 1000, 12)
  raw_labels.npy  : 0 = سليم (NORM فقط) ، 1 = غير سليم (أي مرض)
  raw_amb.npy     : True إذا التسجيل ملتبس (NORM مع مرض بنفس الوقت)
  raw_folds.npy   : رقم الجزء الرسمي (1..10)

التشغيل (مرة وحدة، ياخذ 15-40 دقيقة، ويحتاج حوالي 1.5 جيجا مساحة):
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
    print("تحميل جدول البيانات الوصفي...")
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
    print(f"قراءة {n} إشارة ECG خام... قد يستغرق هذا بعض الوقت.")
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
            print(f"  تمت قراءة {i + 1} / {n}")

    X, y, amb, folds = X[ok], y[ok], amb[ok], folds[ok]

    np.save("raw_signals.npy", X)
    np.save("raw_labels.npy", y)
    np.save("raw_amb.npy", amb)
    np.save("raw_folds.npy", folds)

    print(f"تم الحفظ: {len(y)} عينة | سليم: {int((y == 0).sum())} | غير سليم: {int((y == 1).sum())} | ملتبس: {int(amb.sum())}")


if __name__ == "__main__":
    main()
