"""
run_pruning.py — pruning experiment: original Hybrid (CNN + IRF) vs Hybrid (CNN + IRF + DRC pruning)
Both versions run on exactly the same CNN features (saved by run_exp.py) and the same seed, so the only difference is pruning.

Usage:  python run_pruning.py <variant> <stage>        (DATASET and TEST_FOLD from environment variables, as in run_exp.py)
    variant : base (original IRF, 10 trees) | drc (IRF + pruning) | arf3 (IRF with 3 trees from the start, for comparison:
              is selective pruning better than simply using fewer trees?)
    stage   : raw | prep
Pruning settings are fixed in advance for all datasets (not tuned on test data):
    PRUNE_W=200 (window)  PRUNE_K=200 (check interval in samples)  PRUNE_TAU=0.95 (correlation threshold)  PRUNE_MIN=3 (minimum number of trees)
    PRUNE_WARM=1000 (warm-up: a tree is not checked before it has learned 1000 samples)
Time: IRF processing time only (learning the training data + streaming test-then-train), excluding memory measurement.
Memory: model size in memory (river _raw_memory_usage), measured periodically during learning: mean, peak and final.
"""
import os, sys, time, pickle
import numpy as np
from river import forest
from prune_arf import DRCPrunedARF

variant, stage = sys.argv[1], sys.argv[2]
DS = os.environ.get("DATASET", "raw")
RES = "results" if DS == "raw" else f"results_{DS}"
TF = int(os.environ.get("TEST_FOLD", 10))
TAG = "" if TF == 10 else f"_f{TF}"
REP = int(os.environ.get("REP", 0))                 # timing repetition (same results, different time)
W = int(os.environ.get("PRUNE_W", 200)); K = int(os.environ.get("PRUNE_K", 200))
TAU = float(os.environ.get("PRUNE_TAU", 0.95)); MIN = int(os.environ.get("PRUNE_MIN", 3))
WARM = int(os.environ.get("PRUNE_WARM", 1000))
SEED, N_TREES = 42, 10

d = np.load(f"{RES}/feats/{stage}{TAG}.npz")
Ftr, Fva, Fte, ytr, yva, yte = (d[k] for k in ("Ftr", "Fva", "Fte", "ytr", "yva", "yte"))
mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6                        # same normalization as run_exp.py (training statistics only)
Ftr, Fva, Fte = (Ftr - mu) / sd, (Fva - mu) / sd, (Fte - mu) / sd
toD = lambda r: {i: float(v) for i, v in enumerate(r)}
Dtr, Dva, Dte = [toD(r) for r in Ftr], [toD(r) for r in Fva], [toD(r) for r in Fte]

if variant == "base":
    model = forest.ARFClassifier(n_models=N_TREES, seed=SEED)
elif variant == "arf3":
    model = forest.ARFClassifier(n_models=MIN, seed=SEED)
else:
    model = DRCPrunedARF(n_models=N_TREES, seed=SEED, window=W, check_every=K, corr_tau=TAU, min_models=MIN,
                         warmup=WARM)

MEM_EVERY = max(K, (len(Dtr) + len(Dte)) // 200)               # about 200 memory measurements per run
mem, trees, tlearn = [], [], 0.0


def measure():
    mem.append(model._raw_memory_usage / 1e6)
    trees.append(len(model))


# 1) incremental learning on the training data
n = 0
for x, y in zip(Dtr, ytr):
    t = time.perf_counter(); model.learn_one(x, int(y)); tlearn += time.perf_counter() - t
    n += 1
    if n % MEM_EVERY == 0:
        measure()
val_acc = float(np.mean([model.predict_one(x) == int(y) for x, y in zip(Dva, yva)]))   # not included in the timing

# 2) streaming test: predict first, then learn
pred, prob, tstream = np.zeros(len(yte), dtype=int), np.zeros(len(yte), dtype=np.float32), 0.0
for k, (x, y) in enumerate(zip(Dte, yte)):
    t = time.perf_counter()
    p = model.predict_proba_one(x)
    model.learn_one(x, int(y))
    tstream += time.perf_counter() - t
    prob[k] = p.get(1, 0.0)
    pred[k] = int(max(p, key=p.get) == 1) if p else 0
    n += 1
    if n % MEM_EVERY == 0:
        measure()
measure()

from sklearn.metrics import f1_score
acc = float((pred == yte).mean())
final_mb = len(pickle.dumps(model)) / 1e6
os.makedirs(f"{RES}/prune", exist_ok=True)
name = (f"{variant}{'' if TAU == 0.95 or variant != 'drc' else f'_tau{TAU:g}'}"
        f"{'' if MIN == 3 or variant != 'drc' else f'_min{MIN}'}_{stage}{TAG}" + ("" if REP == 0 else f"_r{REP}"))
np.savez(f"{RES}/prune/{name}.npz", pred=pred, prob=prob, mem=np.array(mem), trees=np.array(trees))
corr = getattr(model, "corr_log", [])
line = (f"Model: hybrid_{name}  (tau={TAU if variant == 'drc' else '-'}, W={W}, K={K}, min={MIN}, warmup={WARM})\n"
        f"Test samples (fold {TF}): {len(yte)}\n"
        f"Stream Accuracy: {acc:.4f}\nVal Accuracy: {val_acc:.4f}\nStream F1: {f1_score(yte, pred):.4f}\n"
        f"Train Learn Time (s): {tlearn:.2f}\nStream Time (s): {tstream:.2f}\nIRF Time (s): {tlearn + tstream:.2f}\n"
        f"CNN Time (s): {float(d['cnn_time']):.2f}\n"
        f"Memory Mean (MB): {np.mean(mem):.3f}\nMemory Peak (MB): {np.max(mem):.3f}\nMemory Final (MB): {mem[-1]:.3f}\n"
        f"Model Size Final (MB): {final_mb:.3f}\n"
        f"Trees Final: {len(model)}\nTrees Mean: {np.mean(trees):.2f}\nTrees Pruned: {getattr(model, 'n_pruned', 0)}\n"
        f"First Prune at Sample: {(model.prune_log[0][0] if getattr(model, 'prune_log', []) else '-')}\n"
        f"Mean Tree Correlation (first/last check): "
        f"{(f'{corr[0][1]:.3f} / {corr[-1][1]:.3f}' if corr else '-')}\n")
print(line)
open(f"{RES}/prune/{name}.txt", "w", encoding="utf-8").write(line)
