"""
data_prep_uci.py
-----------------
يحوّل UCI Heart Disease (920 مريض من 4 مستشفيات: Cleveland, Hungary, Switzerland, VA Long Beach)
لنفس صيغة PTB-XL و MIT-BIH حتى تشتغل عليه نفس النماذج ونفس الكود (run_exp.py):
  uci_signals.npy : (N, 13, 1)  الـ 13 خاصية السريرية كأنها "إشارة" طولها 13 وقناة وحدة
  uci_labels.npy  : 0 = سليم (num = 0) ، 1 = مريض قلب (num = 1..4)
  uci_folds.npy   : أجزاء 1..10 عشوائية متوازنة حسب التسمية (كل سجل = مريض مختلف -> ماكو تسرّب)
القيم الناقصة ('?') تبقى NaN، و run_exp.py يملأها بوسيط (median) بيانات التدريب فقط حتى ما يصير تسرّب.

التشغيل (بعد تنزيل ملفات processed.*.data إلى المجلد uci/):
    python data_prep_uci.py              # كل الـ 920 مريض  -> uci_*.npy     (DATASET=uci)
    python data_prep_uci.py cleveland    # Cleveland فقط (303) -> uci_cl_*.npy (DATASET=uci_cl)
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
print(f"{len(y)} مريض | سليم {(y == 0).sum()} | مريض {(y == 1).sum()}")
print("قيم ناقصة لكل عمود:", {c: int(n) for c, n in zip(COLS, np.isnan(X).sum(0)) if n})

# ترتيب عشوائي ثابت ثم 10 أجزاء متوازنة حسب التسمية
rng = np.random.default_rng(42)
p = rng.permutation(len(y))
X, y = X[p], y[p]
folds = np.zeros(len(y), dtype=np.int64)
for c in (0, 1):
    idx = np.where(y == c)[0]
    folds[idx] = np.arange(len(idx)) % 10 + 1

# القيم الناقصة تبقى NaN هنا، و run_exp.py يملأها بوسيط أجزاء التدريب لكل تجربة (ماكو تسرّب)
np.save(f"{OUT}_signals.npy", X[:, :, None].astype(np.float32))
np.save(f"{OUT}_labels.npy", y)
np.save(f"{OUT}_folds.npy", folds)
for name, m in (("تدريب", folds <= 8), ("تحقق", folds == 9), ("اختبار", folds == 10)):
    print(f"{name}: {m.sum()} مريض | مريض قلب {y[m].mean() * 100:.1f}%")
