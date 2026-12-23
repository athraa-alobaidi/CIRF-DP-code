"""
revision_cnn.py - experiments that need a new CNN (same architecture and training settings as run_exp.py).

    python revision_cnn.py detect      # causal filter + causal automatic QRS detector on the continuous MIT-BIH records
    python revision_cnn.py seed1       # standard preprocessed MIT-BIH windows, CNN seed 1 (also seed2, seed3)
    python revision_cnn.py causal      # CNN trained on the windows produced by 'detect'
    python revision_cnn.py latency     # per-sample latency of preprocessing and CNN inference (batch of 1)

Features are saved to results_mitdb/feats/prep_<variant>.npz (the original files are never changed).
"""
import collections, json, os, sys, time
import numpy as np
from scipy.signal import butter, find_peaks, sosfilt, sosfiltfilt

FS, PRE, POST = 360, 144, 216
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
AAMI = {**{s: 0 for s in "NLRej"}, **{s: 1 for s in "AaJSVEF"}}
BEATS = set("NLRejAaJSVEF/fQ?!")          # '!' (flutter waves) and unclassified beats only prevent a wrong 'false detection'
OUT = "results_revision"


def detect_qrs(x):
    """Causal Pan-Tompkins-type detector on lead 1. Every step uses past samples, plus at most 0.2 s after the peak of the
    integrated signal, which is less than the 0.6 s that the beat window needs anyway. The threshold is halved after 1.66 mean RR intervals without a beat
    (Pan-Tompkins rule, applied forward only: there is no search-back)."""
    b = sosfilt(butter(2, [5, 20], btype="band", fs=FS, output="sos"), x)
    d = np.diff(b, prepend=b[0]) ** 2
    w = int(.12 * FS)
    c = np.cumsum(np.insert(d, 0, np.zeros(w)))
    m = (c[w:] - c[:-w]) / w                                       # causal moving-window integration
    pk, _ = find_peaks(m, distance=int(.2 * FS))
    first = m[:2 * FS].max()
    spk, npk, last, out = .5 * first, .05 * first, -10 ** 9, []
    rr = collections.deque(maxlen=8)
    for p in pk:
        v = min(m[p], 4 * spk)
        late = len(rr) == 8 and p - last > 1.66 * np.mean(rr)       # standard rule: half threshold after a long gap
        if v > (npk + .25 * (spk - npk)) * (.5 if late else 1) and p - last > .2 * FS:
            g = .25 if late else .125
            spk = g * v + (1 - g) * spk
            if last > 0: rr.append(p - last)
            last = p
            a, z = max(0, p - int(.2 * FS)), p + 1                 # the QRS precedes the integration peak
            seg = np.abs(b[a:z]); r = a + int(seg.argmax())
            if not out or r - out[-1] > .2 * FS: out.append(r)
        else:
            npk = .125 * v + .875 * npk
    return np.array(out)


def detect():
    import wfdb
    sos = butter(3, [.5, 40], btype="band", fs=FS, output="sos")
    X, y, rec, pos, rep = [], [], [], [], {}
    lag = []
    for r in DS1 + DS2:
        sig = wfdb.rdrecord(f"mitdb/{r}").p_signal.astype(np.float64)
        ann = wfdb.rdann(f"mitdb/{r}", "atr")
        A = [(s, c) for s, c in zip(ann.sample, ann.symbol) if c in BEATS]
        S = np.array([a[0] for a in A]); used = np.zeros(len(S), bool)
        q = detect_qrs(sig[:, 0])
        f = sosfilt(sos, sig, axis=0)                              # causal filter over the continuous signal
        fp = 0
        for p in q:
            k = int(np.abs(S - p).argmin()); hit = abs(S[k] - p) <= .15 * FS and not used[k]
            if hit: used[k] = True; lag.append(p - S[k])
            else: fp += 1
            if not (PRE <= p < len(sig) - POST): continue
            lab = AAMI.get(A[k][1], -2) if hit else -1             # -1 false detection, -2 unclassified/excluded beat
            if lab == -2: continue
            w = f[p - PRE:p + POST]
            X.append(((w - w.mean(0)) / (w.std(0) + 1e-6)).astype(np.float32)); y.append(lab); rec.append(r); pos.append(p)
        val = np.array([c in AAMI and PRE <= s < len(sig) - POST for s, c in A])
        miss = [AAMI[A[i][1]] for i in np.flatnonzero(val & ~used)]
        rep[r] = dict(ann=len(S), det=len(q), tp=int(used.sum()), fp=fp, missed_normal=miss.count(0), missed_abnormal=miss.count(1))
        print(r, rep[r], flush=True)
    for nm, D in (("DS1", DS1), ("DS2", DS2)):
        tp, fp, n = (sum(rep[r][k] for r in D) for k in ("tp", "fp", "ann"))
        print(f"{nm}: sensitivity {tp / n:.4f}  positive predictivity {tp / (tp + fp):.4f}  missed normal "
              f"{sum(rep[r]['missed_normal'] for r in D)} abnormal {sum(rep[r]['missed_abnormal'] for r in D)}")
    print("median lag of detected R vs annotation (ms):", np.median(lag) / FS * 1000)
    np.savez(f"{OUT}/causal_windows.npz", X=np.stack(X), y=np.array(y), rec=np.array(rec), pos=np.array(pos))
    json.dump(rep, open(f"{OUT}/causal_detector.json", "w"))


def standard_windows():
    """same operation as run_exp.preprocess (zero-phase filter and z-score per window), in chunks to save memory"""
    X = np.load("mitdb_signals.npy", mmap_mode="r")
    sos = butter(3, [.5, 40], btype="band", fs=FS, output="sos")
    Z = np.empty(X.shape, np.float32)
    for i in range(0, len(X), 5000):
        a = sosfiltfilt(sos, np.asarray(X[i:i + 5000]), axis=1).astype(np.float32)
        Z[i:i + 5000] = (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)
    return Z, np.load("mitdb_labels.npy"), np.load("mitdb_folds.npy")


def build(T=360, C=2):
    from tensorflow import keras
    from tensorflow.keras import layers as L
    inp = x = keras.Input(shape=(T, C))
    for f in (32, 64, 128):
        x = L.Conv1D(f, 7, padding="same", activation="relu")(x)
        x = L.BatchNormalization()(x)
        x = L.MaxPooling1D(2)(x)
    g = L.GlobalAveragePooling1D()(x)
    out = L.Dense(1, activation="sigmoid")(L.Dropout(.3)(g))
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return m, keras.Model(inp, g)


def train(variant):
    dst = f"results_mitdb/feats/prep_{variant}.npz"
    if os.path.exists(dst): return print(dst, "exists")
    from tensorflow import keras
    rec = None
    if variant == "causal":
        d = np.load(f"{OUT}/causal_windows.npz"); X, y, rec = d["X"], d["y"], d["rec"]
        folds = np.where(np.isin(rec, DS2), 10, np.random.default_rng(42).integers(1, 10, len(y)))
        folds[(folds < 10) & (y < 0)] = 0                          # false detections are not used for training
        seed = 42
    else:
        X, y, folds = standard_windows(); seed = int(variant[4:])
    keras.utils.set_random_seed(seed)
    tr, va, te = (folds >= 1) & (folds <= 8), folds == 9, folds == 10
    m, ext = build()
    t = time.time()
    m.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=40, batch_size=64, verbose=2, callbacks=[
        keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True, monitor="val_loss"),
        keras.callbacks.ReduceLROnPlateau(patience=3, factor=.5)])
    F = [ext.predict(X[k], batch_size=256, verbose=0) for k in (tr, va, te)]
    extra = {} if rec is None else {"rec": rec[te]}
    np.savez(dst + ".tmp.npz", Ftr=F[0], Fva=F[1], Fte=F[2], ytr=y[tr], yva=y[va], yte=y[te], cnn_time=time.time() - t, **extra)
    os.replace(dst + ".tmp.npz", dst)
    print("saved", dst, round(time.time() - t), "s")


def latency():
    import tensorflow as tf
    X = np.load("mitdb_signals.npy", mmap_mode="r")
    m, ext = build()                                               # latency does not depend on the weight values
    f = tf.function(lambda a: ext(a, training=False), input_signature=[tf.TensorSpec((1, 360, 2), tf.float32)])
    sos = butter(3, [.5, 40], btype="band", fs=FS, output="sos")
    a, b = [], []
    for i in range(3300):
        t = time.perf_counter()
        w = sosfiltfilt(sos, X[i], axis=0).astype(np.float32); w = (w - w.mean(0)) / (w.std(0) + 1e-6)
        t1 = time.perf_counter(); f(w[None]).numpy(); t2 = time.perf_counter()
        if i >= 300: a.append(t1 - t); b.append(t2 - t1)           # the first 300 calls are warm-up
    q = lambda v: dict(zip(("median", "p95", "p99"), (np.percentile(v, [50, 95, 99]) * 1e3).round(3).tolist()))
    macs = 360 * 7 * 2 * 32 + 180 * 7 * 32 * 64 + 90 * 7 * 64 * 128
    R = dict(preprocessing_ms=q(a), cnn_ms=q(b), samples=len(a), parameters_total=int(m.count_params()),
             parameters_extractor=int(ext.count_params()), macs=macs)
    print(json.dumps(R)); json.dump(R, open(f"{OUT}/latency.json", "w"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    v = sys.argv[1]
    {"detect": detect, "latency": latency}.get(v, lambda: train(v))()
