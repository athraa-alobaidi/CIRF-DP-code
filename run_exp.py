"""
run_exp.py  —  تجربة موحّدة بالتقسيم الرسمي (تدريب 1-8، تحقق 9، اختبار تدفقي 10)

الاستخدام:
    python run_exp.py <model> <stage>
    model : cnn1d | resnet | gru | lstm | vfdt | rf | hybrid (CNN + RF) | hybrid_vfdt (CNN + VFDT)
            feats (يدرب الـ CNN ويحفظ خصائصه فقط، لتجربة التقليم)
    stage : raw  (بدون معالجة مسبقة)
            prep (مع معالجة مسبقة)

أمثلة:
    python run_exp.py cnn1d raw
    python run_exp.py cnn1d prep
"""
import sys, os, time, pickle
import numpy as np

model_name = sys.argv[1] if len(sys.argv) > 1 else "cnn1d"
stage = sys.argv[2] if len(sys.argv) > 2 else "raw"
EPOCHS = 40
CHUNK = 200
SEED = 42
np.random.seed(SEED)

# ---------------------------------------------------------------- البيانات
# DATASET=mitdb يشغّل على MIT-BIH (النتائج في results_mitdb/) ، DATASET=uci على UCI Heart Disease ، الافتراضي PTB-XL
DS = os.environ.get("DATASET", "raw")
RES = "results" if DS == "raw" else f"results_{DS}"
FS = {"raw": 100, "mitdb": 360}.get(DS)          # UCI جدولية: ماكو تردد
X = np.load(f"{DS}_signals.npy")
y = np.load(f"{DS}_labels.npy")
folds = np.load(f"{DS}_folds.npy")
amb = np.load(f"{DS}_amb.npy") if os.path.exists(f"{DS}_amb.npy") else np.zeros(len(y), dtype=bool)
T, C = X.shape[1], X.shape[2]
# TEST_FOLD=k يخلي الجزء k اختبار والجزء الذي قبله تحقق (لتكرار التجربة 10 مرات) ، الافتراضي 10 (تحقق 9)
TF = int(os.environ.get("TEST_FOLD", 10))
VF = TF - 1 if TF > 1 else 10
TRAIN = (folds != TF) & (folds != VF)
TAG = "" if TF == 10 else f"_f{TF}"
TABULAR = DS.startswith("uci") or DS in ("stress", "heartfail")   # بيانات جدولية (مو إشارات)
# إعدادات تُضبط على بيانات التحقق فقط (الافتراضي = الإعداد الأصلي)
RF_TREES = int(os.environ.get("RF_TREES", 10))
CNN_LR = float(os.environ.get("CNN_LR", 1e-3))
TAG += ("" if RF_TREES == 10 else f"_t{RF_TREES}") + ("" if CNN_LR == 1e-3 else f"_lr{CNN_LR:g}")
if np.isnan(X).any():  # UCI: ملء القيم الناقصة بوسيط بيانات التدريب فقط
    X = np.where(np.isnan(X), np.nanmedian(X[TRAIN], axis=0, keepdims=True), X).astype(np.float32)


def preprocess(X):
    """معالجة مسبقة: فلتر 0.5-40Hz + تطبيع لكل قناة لكل تسجيل"""
    if TABULAR:  # بيانات جدولية: ماكو فلتر، تطبيع كل عمود بإحصاءات التدريب فقط
        if DS == "uci_cl":  # Cleveland: ترميز one-hot للأعمدة الفئوية cp, restecg, slope, thal
            cats = {2: (1, 2, 3, 4), 6: (0, 1, 2), 10: (1, 2, 3), 12: (3, 6, 7)}
            X2 = X[:, :, 0]
            oh = [(np.isclose(X2[:, c], v)).astype(np.float32)[:, None] for c, vs in cats.items() for v in vs]
            keep = [c for c in range(X2.shape[1]) if c not in cats]
            X = np.concatenate([X2[:, keep]] + oh, axis=1)[:, :, None]
        m = X[TRAIN].mean(axis=0, keepdims=True)
        s = X[TRAIN].std(axis=0, keepdims=True) + 1e-6
        return ((X - m) / s).astype(np.float32)
    from scipy.signal import butter, sosfiltfilt
    sos = butter(3, [0.5, 40], btype="band", fs=FS, output="sos")
    X = sosfiltfilt(sos, X, axis=1).astype(np.float32)
    m = X.mean(axis=1, keepdims=True)
    s = X.std(axis=1, keepdims=True) + 1e-6
    return ((X - m) / s).astype(np.float32)


if stage == "prep":
    print("معالجة مسبقة (فلتر + تطبيع)...")
    X = preprocess(X)
    T, C = X.shape[1], X.shape[2]       # قد يتغير عدد الأعمدة (one-hot)
else:
    print("بدون أي معالجة مسبقة (إشارات خام)")

tr = TRAIN
va = folds == VF
te = folds == TF
if stage == "prep":  # إزالة التسجيلات الملتبسة من التدريب والتحقق فقط
    tr = tr & ~amb
    va = va & ~amb

Xtr, ytr, Xva, yva, Xte, yte = X[tr], y[tr], X[va], y[va], X[te], y[te]
print(f"تدريب {len(ytr)} | تحقق {len(yva)} | اختبار {len(yte)}")


# ---------------------------------------------------------------- ميزات للنماذج الشجرية
def features(X, rich):
    if TABULAR:  # الخصائص السريرية نفسها هي الميزات
        return X[:, :, 0].astype(np.float32)
    from scipy.stats import skew, kurtosis
    f = [X.mean(1), X.std(1), X.min(1), X.max(1)]
    if rich:
        f += [skew(X, axis=1), kurtosis(X, axis=1),
              np.abs(np.diff(X, axis=1)).mean(1),
              np.percentile(X, 25, axis=1), np.percentile(X, 75, axis=1)]
        P = np.abs(np.fft.rfft(X, axis=1)) ** 2
        nb = P.shape[1]                                   # 501 في PTB-XL (نفس الحزم الأصلية)
        edges = [round(e * nb / 501) for e in (0, 50, 150, 300, 501)]
        for lo, hi in zip(edges[:-1], edges[1:]):
            f.append(np.log1p(P[:, lo:hi].sum(1)))
    return np.concatenate(f, axis=1).astype(np.float32)


# ---------------------------------------------------------------- نماذج Keras
def build_keras(name):
    from tensorflow import keras
    from tensorflow.keras import layers as L
    inp = keras.Input(shape=(T, C))
    if name == "cnn1d":
        x = inp
        pool_pad = "same" if T < 8 else "valid"   # مدخل قصير جداً (مثل 6 خصائص) يصير طوله صفر بعد 3 تصغيرات
        for f in (32, 64, 128):
            x = L.Conv1D(f, 7, padding="same", activation="relu")(x)
            x = L.BatchNormalization()(x)
            x = L.MaxPooling1D(2, padding=pool_pad)(x)
        x = L.GlobalAveragePooling1D()(x)
        x = L.Dropout(0.3)(x)
    elif name == "resnet":
        x = L.Conv1D(32, 7, padding="same")(inp)
        for f in (32, 64, 128):
            sc = L.Conv1D(f, 1, padding="same")(x)
            h = L.Conv1D(f, 7, padding="same", activation="relu")(x)
            h = L.BatchNormalization()(h)
            h = L.Conv1D(f, 7, padding="same")(h)
            x = L.Activation("relu")(L.Add()([sc, h]))
            x = L.MaxPooling1D(2)(x)
        x = L.GlobalAveragePooling1D()(x)
        x = L.Dropout(0.3)(x)
    else:  # gru / lstm  (نقلّل الطول أولاً ليصير التدريب أسرع)
        x = L.AveragePooling1D(5)(inp) if T >= 50 else inp   # البيانات الجدولية قصيرة، ما نقلّلها
        cell = L.GRU if name == "gru" else L.LSTM
        x = cell(64, return_sequences=True)(x)
        x = cell(64)(x)
        x = L.Dropout(0.3)(x)
    out = L.Dense(1, activation="sigmoid")(x)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(CNN_LR), loss="binary_crossentropy", metrics=["accuracy"])
    return m


t0 = time.time()
os.makedirs(RES, exist_ok=True)

if model_name in ("cnn1d", "resnet", "gru", "lstm"):
    from tensorflow import keras
    model = build_keras(model_name)
    cb = [keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True, monitor="val_loss"),
          keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5)]
    model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=64, callbacks=cb, verbose=2)

    val_acc = float(((model.predict(Xva, verbose=0).ravel() > 0.5) == yva).mean())
    # تحقق ثابت على الجزء 10 (بدون تعلم إضافي) كمرجع
    static_acc =float(((model.predict(Xte, verbose=0).ravel() > 0.5) == yte).mean())

    # تقييم تدفقي: اختبر الدفعة ثم تعلّم منها (Test-then-Train)
    model.optimizer.learning_rate = 1e-4
    p_stream = np.zeros(len(yte), dtype=np.float32)      # احتمال كل عينة قبل التعلّم منها
    for i in range(0, len(yte), CHUNK):
        xb, yb = Xte[i:i + CHUNK], yte[i:i + CHUNK]
        p_stream[i:i + CHUNK] = model.predict(xb, verbose=0).ravel()
        model.fit(xb, yb, epochs=1, batch_size=32, verbose=0)
    pred_stream = (p_stream > 0.5).astype(int)
    acc = float((pred_stream == yte).mean())
    model.save("_tmp_model.keras")
    size_mb = os.path.getsize("_tmp_model.keras") / 1e6
    os.remove("_tmp_model.keras")

else:  # vfdt / rf / hybrid  عبر river
    from river import tree, forest
    rich = stage == "prep"
    cnn_mb = 0.0
    if model_name in ("hybrid", "hybrid_vfdt", "feats"):
        # هجين: 1D-CNN يتدرب على بيانات التدريب فقط ثم يُجمَّد ويصير مستخرج خصائص،
        # وخصائصه (خرج GlobalAveragePooling = 128 رقم) تدخل Incremental RF (hybrid) أو VFDT (hybrid_vfdt) للتصنيف التدفقي
        from tensorflow import keras
        cnn = build_keras("cnn1d")
        cb = [keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True, monitor="val_loss"),
              keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5)]
        cnn.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=64, callbacks=cb, verbose=2)
        gap = next(l for l in cnn.layers if isinstance(l, keras.layers.GlobalAveragePooling1D))
        extractor = keras.Model(cnn.input, gap.output)
        extractor.trainable = False                    # تجميد الأوزان
        Ftr, Fva, Fte = (extractor.predict(a, batch_size=256, verbose=0) for a in (Xtr, Xva, Xte))
        cnn_mb = cnn.count_params() * 4 / 1e6
        # حفظ الخصائص حتى تجربة التقليم (run_pruning.py) تستخدم نفس الخصائص بالضبط للنسختين
        os.makedirs(f"{RES}/feats", exist_ok=True)
        np.savez(f"{RES}/feats/{stage}{TAG}.npz", Ftr=Ftr, Fva=Fva, Fte=Fte, ytr=ytr, yva=yva, yte=yte,
                 cnn_time=time.time() - t0, cnn_mb=cnn_mb)
        if model_name == "feats":
            sys.exit(0)
    else:
        Ftr, Fva, Fte = features(Xtr, rich), features(Xva, rich), features(Xte, rich)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    Ftr, Fva, Fte = (Ftr - mu) / sd, (Fva - mu) / sd, (Fte - mu) / sd
    if model_name in ("vfdt", "hybrid_vfdt"):
        model = tree.HoeffdingTreeClassifier(grace_period=100, delta=1e-5)
    else:
        model = forest.ARFClassifier(n_models=RF_TREES, seed=SEED)
    toD = lambda r: {i: float(v) for i, v in enumerate(r)}
    for r, l in zip(Ftr, ytr):
        model.learn_one(toD(r), int(l))
    val_acc = float(np.mean([model.predict_one(toD(r)) == int(l) for r, l in zip(Fva, yva)]))
    # دقة ثابتة: النموذج يتنبأ بكل الاختبار بدون ما يتعلم منه (وقتها لا يُحسب ضمن Total Time)
    ts = time.time()
    static_acc = float(np.mean([model.predict_one(toD(r)) == int(l) for r, l in zip(Fte, yte)]))
    t0 += time.time() - ts
    p_stream = np.zeros(len(yte), dtype=np.float32)
    pred_stream = np.zeros(len(yte), dtype=int)
    for k, (r, l) in enumerate(zip(Fte, yte)):
        d = toD(r)
        pred_stream[k] = int(model.predict_one(d) == 1)
        p_stream[k] = model.predict_proba_one(d).get(1, 0.0)
        model.learn_one(d, int(l))
    acc = float((pred_stream == yte).mean())
    size_mb = len(pickle.dumps(model)) / 1e6 + cnn_mb

elapsed = time.time() - t0
from sklearn.metrics import f1_score, roc_auc_score, recall_score
f1, auc, sens = f1_score(yte, pred_stream), roc_auc_score(yte, p_stream), recall_score(yte, pred_stream)
os.makedirs(f"{RES}/probs", exist_ok=True)
np.savez(f"{RES}/probs/{model_name}_{stage}{TAG}.npz", stream=p_stream, pred=pred_stream, time=elapsed)
line = (f"Model: {model_name}_{stage}{TAG}\nTest samples (fold {TF}): {len(yte)}\n"
        f"Stream Accuracy: {acc:.4f}\nStatic Accuracy (before streaming): {static_acc:.4f}\n"
        f"Val Accuracy (fold {VF}): {val_acc:.4f}\nStream F1: {f1:.4f}\nStream AUC: {auc:.4f}\nStream Sensitivity: {sens:.4f}\n"
        f"Total Time (s): {elapsed:.2f}\nModel Size (MB): {size_mb:.2f}\n")
print("\n" + "=" * 40 + "\n" + line + "=" * 40)
with open(f"{RES}/{model_name}_{stage}{TAG}_exp.txt", "w", encoding="utf-8") as f:
    f.write(line)
