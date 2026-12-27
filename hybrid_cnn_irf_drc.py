"""
hybrid_cnn_irf_drc.py — complete code of the proposed model in a single file:
    Preprocessing -> 1D-CNN (trained once, then kept fixed) -> Incremental Random Forest (test-then-train)
    + Dynamic Tree Pruning with Diversity and Redundancy Check (DRC)
    + measurement of accuracy, memory usage and execution time
Combines run_exp.py (data, preprocessing and CNN), prune_arf.py (DRC) and run_pruning.py (evaluation) in ordered steps.
Reads the prepared data (<dataset>_signals.npy, _labels.npy and _folds.npy) and writes no result files (prints only).

Usage:  python hybrid_cnn_irf_drc.py <dataset> <stage> [variant]
    dataset : raw (PTB-XL) | mitdb | uci | stress | heartfail
    stage   : raw (no preprocessing) | prep (with preprocessing)
    variant : drc (proposed, default) | base (original IRF without pruning)
Example:  python hybrid_cnn_irf_drc.py stress prep
"""
import sys, os, time, collections
import numpy as np

# ============================================================ 0) Settings
DS = sys.argv[1] if len(sys.argv) > 1 else "stress"
STAGE = sys.argv[2] if len(sys.argv) > 2 else "prep"
VARIANT = sys.argv[3] if len(sys.argv) > 3 else "drc"
SEED, EPOCHS, TEST_FOLD = 42, 40, 10
N_TREES, W, K, TAU, MIN_TREES, WARMUP = 10, 200, 200, 0.95, 3, 1000
TABULAR = DS in ("uci", "stress", "heartfail")
FS = {"raw": 100, "mitdb": 360}.get(DS)
np.random.seed(SEED)

# ============================================================ 1) Data and split
X = np.load(f"{DS}_signals.npy")
y = np.load(f"{DS}_labels.npy")
folds = np.load(f"{DS}_folds.npy")
amb = np.load(f"{DS}_amb.npy") if os.path.exists(f"{DS}_amb.npy") else np.zeros(len(y), dtype=bool)
VAL_FOLD = TEST_FOLD - 1
TRAIN = (folds != TEST_FOLD) & (folds != VAL_FOLD)
if np.isnan(X).any():                                   # missing values: training-data median only
    X = np.where(np.isnan(X), np.nanmedian(X[TRAIN], axis=0, keepdims=True), X).astype(np.float32)


# ============================================================ 2) Preprocessing
def preprocess(X):
    if TABULAR:                                         # tabular: normalize each column with training statistics only
        m, s = X[TRAIN].mean(0, keepdims=True), X[TRAIN].std(0, keepdims=True) + 1e-6
        return ((X - m) / s).astype(np.float32)
    from scipy.signal import butter, sosfiltfilt        # ECG: 0.5-40 Hz filter + per-record normalization
    sos = butter(3, [0.5, 40], btype="band", fs=FS, output="sos")
    X = sosfiltfilt(sos, X, axis=1).astype(np.float32)
    return ((X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)).astype(np.float32)


tr, va, te = TRAIN, folds == VAL_FOLD, folds == TEST_FOLD
if STAGE == "prep":
    X = preprocess(X)
    tr, va = tr & ~amb, va & ~amb                       # ambiguous records are removed from training and validation only
Xtr, ytr, Xva, yva, Xte, yte = X[tr], y[tr], X[va], y[va], X[te], y[te]
T, C = X.shape[1], X.shape[2]
print(f"[1-2] data {DS} ({STAGE}): train {len(ytr)} | validation {len(yva)} | test stream {len(yte)}")

# ============================================================ 3) 1D-CNN: trained once on the training data only, then kept fixed
from tensorflow import keras
from tensorflow.keras import layers as L

t_cnn = time.time()
inp = keras.Input(shape=(T, C))
x = inp
for f in (32, 64, 128):
    x = L.Conv1D(f, 7, padding="same", activation="relu")(x)
    x = L.BatchNormalization()(x)
    x = L.MaxPooling1D(2, padding="same" if T < 8 else "valid")(x)
gap = L.GlobalAveragePooling1D()(x)
out = L.Dense(1, activation="sigmoid")(L.Dropout(0.3)(gap))
cnn = keras.Model(inp, out)
cnn.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
cnn.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=64, verbose=2,
        callbacks=[keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True, monitor="val_loss"),
                   keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5)])
extractor = keras.Model(cnn.input, gap)                 # feature extractor = Global Average Pooling output
extractor.trainable = False                             # weights kept fixed (not updated)
Ftr, Fte = (extractor.predict(a, batch_size=256, verbose=0) for a in (Xtr, Xte))
mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6                 # standardization with training statistics only
Ftr, Fte = (Ftr - mu) / sd, (Fte - mu) / sd
print(f"[3] 1D-CNN trained and kept fixed: {Ftr.shape[1]} deep features per sample ({time.time() - t_cnn:.0f} s)")

# ============================================================ 4) Incremental RF + DRC
from river import forest, metrics
from river.utils.random import poisson


class DRCPrunedARF(forest.ARFClassifier):
    """Adaptive (Incremental) RF + Dynamic Tree Pruning with Diversity and Redundancy Check.
    Each tree's predictions on the last W samples are stored; every K samples: Pearson correlation between each pair of trees; if >= TAU the weaker tree is removed
    (never below MIN_TREES). A tree is checked only after WARMUP samples and only if it has split. Without pruning (TAU > 1) = exactly the original ARF."""

    def __init__(self, n_models=10, window=200, check_every=200, corr_tau=0.95, min_models=3, warmup=1000, seed=None):
        super().__init__(n_models=n_models, seed=seed)
        self.window, self.check_every, self.corr_tau = window, check_every, corr_tau
        self.min_models, self.warmup = min_models, warmup
        self._seen, self._buf_p, self._buf_c, self._ids, self._age = 0, [], [], [], []
        self.prune_log = []

    def _sync_buffers(self):                            # new window for any new tree (start or drift replacement)
        while len(self._ids) < len(self.data):
            self._buf_p.append(collections.deque(maxlen=self.window))
            self._buf_c.append(collections.deque(maxlen=self.window))
            self._ids.append(None); self._age.append(0)
        for i, m in enumerate(self.data):
            if self._ids[i] is not m:
                self._ids[i] = m; self._buf_p[i].clear(); self._buf_c[i].clear(); self._age[i] = 0

    def learn_one(self, x, y, **kwargs):
        if len(self) == 0:
            self._init_ensemble(sorted(x.keys()))
        self._sync_buffers()
        for i, model in enumerate(self):                # same loop as ARF, also storing each tree's prediction in the window
            proba = model.predict_proba_one(x)
            y_pred = max(proba, key=proba.get) if proba else None
            self._buf_p[i].append(proba.get(1, 0.0)); self._buf_c[i].append(y_pred == y); self._age[i] += 1
            self._metrics[i].update(y_true=y, y_pred=(proba if isinstance(self.metric, metrics.base.ClassificationMetric)
                                                     and not self.metric.requires_labels else y_pred))
            k = poisson(rate=self.lambda_value, rng=self._rng)          # online bagging
            if k > 0:
                if not self._warning_detection_disabled and self._background[i] is not None:
                    self._background[i].learn_one(x=x, y=y, w=k)
                model.learn_one(x=x, y=y, w=k)
                drift_input = None
                if not self._warning_detection_disabled:
                    drift_input = self._drift_detector_input(i, y, y_pred)
                    self._warning_detectors[i].update(drift_input)
                    if self._warning_detectors[i].drift_detected:     # warning: start a background tree
                        self._background[i] = self._new_base_model()
                        self._warning_detectors[i] = self.warning_detector.clone()
                        self._warning_tracker[i] += 1
                if not self._drift_detection_disabled:
                    drift_input = drift_input if drift_input is not None else self._drift_detector_input(i, y, y_pred)
                    self._drift_detectors[i].update(drift_input)
                    if self._drift_detectors[i].drift_detected:       # drift: the background tree replaces the tree
                        if not self._warning_detection_disabled and self._background[i] is not None:
                            self.data[i] = self._background[i]; self._background[i] = None
                            self._warning_detectors[i] = self.warning_detector.clone()
                        else:
                            self.data[i] = self._new_base_model()
                        self._drift_detectors[i] = self.drift_detector.clone()
                        self._metrics[i] = self.metric.clone()
                        self._drift_tracker[i] += 1
        self._seen += 1
        if self._seen % self.check_every == 0:
            self._sync_buffers(); self._prune()

    def _prune(self):                                   # diversity/redundancy check + removal
        full = [i for i in range(len(self)) if len(self._buf_p[i]) == self.window and self._age[i] >= self.warmup
                and self.data[i].n_leaves > 1]
        if len(full) < 2 or self.corr_tau > 1:
            return
        P = np.array([self._buf_p[i] for i in full], dtype=float)
        acc = np.array([np.mean(self._buf_c[i]) for i in full])
        sdv = P.std(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            Cm = np.corrcoef(P)
        for a in range(len(full)):
            for b in range(len(full)):
                if sdv[a] == 0 or sdv[b] == 0:
                    Cm[a, b] = 1.0 if np.allclose(P[a], P[b]) else 0.0
        iu = np.triu_indices(len(full), 1)
        pairs = sorted(((Cm[a, b], a, b) for a, b in zip(*iu) if Cm[a, b] >= self.corr_tau), reverse=True)
        removed = set()
        for _, a, b in pairs:
            if len(self) - len(removed) <= self.min_models:
                break
            if a not in removed and b not in removed:
                removed.add(a if acc[a] < acc[b] else b)
        for j in sorted((full[r] for r in removed), reverse=True):
            self._remove(j)
        if removed:
            self.prune_log.append((self._seen, len(self)))

    def _remove(self, i):                               # remove the tree with its detectors and background tree
        del self.data[i]; del self._metrics[i]
        del self._buf_p[i]; del self._buf_c[i]; del self._ids[i]; del self._age[i]
        if not self._drift_detection_disabled:
            del self._drift_detectors[i]
            self._drift_tracker = collections.defaultdict(
                int, {(k if k < i else k - 1): v for k, v in self._drift_tracker.items() if k != i})
        if not self._warning_detection_disabled:
            del self._warning_detectors[i]; del self._background[i]
            self._warning_tracker = collections.defaultdict(
                int, {(k if k < i else k - 1): v for k, v in self._warning_tracker.items() if k != i})


model = (DRCPrunedARF(n_models=N_TREES, window=W, check_every=K, corr_tau=TAU, min_models=MIN_TREES, warmup=WARMUP,
                      seed=SEED) if VARIANT == "drc" else forest.ARFClassifier(n_models=N_TREES, seed=SEED))
toD = lambda r: {i: float(v) for i, v in enumerate(r)}
Dtr, Dte = [toD(r) for r in Ftr], [toD(r) for r in Fte]
mem, exec_time = [], 0.0
MEM_EVERY = max(K, (len(Dtr) + len(Dte)) // 200)


def measure():                                          # memory usage (outside the timing)
    mem.append(model._raw_memory_usage / 1e6)


# ---- 4a) initial training of the forest on the training-data features
n = 0
for xd, yy in zip(Dtr, ytr):
    t = time.perf_counter(); model.learn_one(xd, int(yy)); exec_time += time.perf_counter() - t
    n += 1
    if n % MEM_EVERY == 0:
        measure()

# ============================================================ 5) Stream: test-then-train
pred = np.zeros(len(yte), dtype=int)
for k_, (xd, yy) in enumerate(zip(Dte, yte)):
    t = time.perf_counter()
    p = model.predict_proba_one(xd)                     # TEST first (the true label has not arrived yet)
    model.learn_one(xd, int(yy))                        # then TRAIN with the true label
    exec_time += time.perf_counter() - t
    pred[k_] = int(max(p, key=p.get) == 1) if p else 0
    n += 1
    if n % MEM_EVERY == 0:
        measure()
measure()

# ============================================================ 6) Results
print(f"\n[4-6] Hybrid 1D-CNN + Incremental RF ({'with DRC pruning' if VARIANT == 'drc' else 'original'})")
print(f"  stream accuracy     : {(pred == yte).mean():.4f}")
print(f"  execution time (IRF): {exec_time:.2f} s")
print(f"  memory usage        : mean {np.mean(mem):.3f} MB | peak {np.max(mem):.3f} MB")
print(f"  trees               : {N_TREES} -> {len(model)}")
for s, nt in getattr(model, "prune_log", []):
    print(f"  pruning at sample {s}: trees -> {nt}")
