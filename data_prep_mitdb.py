"""
data_prep_mitdb.py
-------------------
ينزّل MIT-BIH Arrhythmia Database من PhysioNet ويقطّعها إلى نبضات بنفس صيغة PTB-XL الخام:
  mitdb_signals.npy : نبضات خام (N, 360, 2) = ثانية وحدة حول قمة R (0.4 قبلها + 0.6 بعدها) ، قناتان ، 360Hz ، mV
  mitdb_labels.npy  : 0 = نبضة طبيعية (AAMI N) ، 1 = غير طبيعية (AAMI S + V + F)
  mitdb_folds.npy   : تقسيم حسب المريض (inter-patient, de Chazal 2004):
                        DS1 (22 تسجيل) -> أجزاء 1..9 (تدريب 1-8 ، تحقق 9)
                        DS2 (22 تسجيل) -> جزء 10 (اختبار تدفقي، مرضى ما شافهم النموذج أبداً)
  تسجيلات منظم ضربات القلب (102, 104, 107, 217) مستبعدة حسب معيار AAMI.
  نبضات الاختبار مرتبة زمنياً داخل كل تسجيل (تدفق طبيعي).

التشغيل (مرة وحدة):
    python data_prep_mitdb.py
"""
import os
import numpy as np
import wfdb

DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
AAMI = {**{s: 0 for s in "NLRej"}, **{s: 1 for s in "AaJSVEF"}}    # Q (غير مصنفة) مستبعدة
PRE, POST = 144, 216                                                 # 0.4 ث قبل R و 0.6 ث بعدها

if not os.path.exists("mitdb/100.dat"):
    print("تحميل MIT-BIH من PhysioNet...")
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
    print(f"  {rec}: {n} نبضة")

X, y, folds = np.stack(X), np.array(y, dtype=np.int64), np.array(folds, dtype=np.int64)
np.save("mitdb_signals.npy", X)
np.save("mitdb_labels.npy", y)
np.save("mitdb_folds.npy", folds)
for name, m in (("تدريب+تحقق (DS1)", folds <= 9), ("اختبار (DS2)", folds == 10)):
    print(f"{name}: {m.sum()} نبضة | طبيعية {(y[m] == 0).sum()} | غير طبيعية {(y[m] == 1).sum()}")
