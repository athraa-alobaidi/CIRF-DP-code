"""
revision_exps.py - experiments requested by the IJIES reviewers.

All runs use the CNN features already saved in results*/feats and the same test-then-train protocol as run_pruning.py.
Each run is written to results_revision/<name>.json + .npz as soon as it ends; finished runs are skipped, so the
queue can be restarted after a power cut:

    python revision_exps.py list            # planned runs and their state
    python revision_exps.py all [group]     # run everything that is missing (optionally one group)
    python revision_exps.py smoke           # short check on a few samples (nothing is saved)
"""
import collections, gc, json, os, pickle, sys, time
import numpy as np
from river import ensemble, forest, imblearn, tree
from prune_arf import DRCPrunedARF

OUT = "results_revision"
CACHE = f"{OUT}/_trained"
RES = {"ptbxl": "results", "mitdb": "results_mitdb", "uci": "results_uci", "stress": "results_stress",
       "heartfail": "results_heartfail"}
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]


class PruneVariant(DRCPrunedARF):
    """Same check schedule, eligibility and number of removed trees as DRC; only the choice of the tree differs.
    rule = corr      : DRC (reference)
           random    : a random eligible tree
           accuracy  : the eligible trees with the lowest window accuracy (correlation is not used for the choice)
           classrank : class-wise accuracy ranks fused with inverse class frequency; the best tree of each class is
                       protected (inspired by CCRP, not the authors' code)"""

    def __init__(self, rule="corr", **kw):
        super().__init__(**kw)
        self.rule = rule
        self.active = True
        self._yw = collections.deque(maxlen=self.window)
        self._prng = np.random.default_rng(self.seed)

    def learn_one(self, x, y, **kw):
        self._yw.append(int(y))
        super().learn_one(x, y, **kw)

    def _prune(self):
        if not self.active:
            return
        if self.rule == "corr":
            return super()._prune()
        full = [i for i in range(len(self)) if len(self._buf_p[i]) == self.window and self._age[i] >= self.warmup
                and self.data[i].n_leaves > 1]
        if len(full) < 2:
            return
        P = np.array([self._buf_p[i] for i in full], dtype=float)
        ok = np.array([self._buf_c[i] for i in full], dtype=float)
        acc, sd = ok.mean(1), P.std(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.corrcoef(P)
        for a in range(len(full)):
            for b in range(len(full)):
                if sd[a] == 0 or sd[b] == 0:
                    C[a, b] = 1.0 if np.allclose(P[a], P[b]) else 0.0
        iu = np.triu_indices(len(full), 1)
        gone = set()                                     # number of trees that DRC would remove here
        for _, a, b in sorted(((C[a, b], a, b) for a, b in zip(*iu) if C[a, b] >= self.corr_tau), reverse=True):
            if len(self) - len(gone) <= self.min_models:
                break
            if a not in gone and b not in gone:
                gone.add(a if acc[a] < acc[b] else b)
        r = len(gone)
        if r == 0:
            return
        if self.rule == "random":
            pick = self._prng.choice(len(full), r, replace=False)
        elif self.rule == "accuracy":
            pick = np.argsort(acc, kind="stable")[:r]
        else:
            yw = np.array(self._yw)
            score, keep = np.zeros(len(full)), set()
            for c in np.unique(yw):
                ca = ok[:, yw == c].mean(1)
                score += np.array([(ca < v).sum() + 0.5 * ((ca == v).sum() - 1) for v in ca]) / (yw == c).mean()
                keep.add(int(np.argmax(ca)))
            pick = [j for j in np.argsort(score, kind="stable") if j not in keep][:r]
        for j in sorted((full[int(q)] for q in pick), reverse=True):
            self._remove(j)
        self.n_pruned += len(pick)
        self.prune_log.append((self._seen, len(self)))


def make(name, seed):
    ht = tree.HoeffdingTreeClassifier
    if name == "base": return forest.ARFClassifier(n_models=10, seed=seed)
    if name == "arf3": return forest.ARFClassifier(n_models=3, seed=seed)
    if name in ("drc", "once", "late"): return PruneVariant("corr", n_models=10, seed=seed)
    if name in ("drc5", "drc7"): return PruneVariant("corr", n_models=10, seed=seed, min_models=int(name[3:]))
    if name in ("random", "accuracy", "classrank"): return PruneVariant(name, n_models=10, seed=seed)
    if name == "srp": return ensemble.SRPClassifier(n_models=10, seed=seed)
    if name == "levbag": return ensemble.LeveragingBaggingClassifier(model=ht(), n_models=10, seed=seed)
    if name == "adwinbag": return ensemble.ADWINBaggingClassifier(model=ht(), n_models=10, seed=seed)
    if name == "hat": return tree.HoeffdingAdaptiveTreeClassifier(seed=seed)
    if name == "arf_os":
        return imblearn.RandomOverSampler(forest.ARFClassifier(n_models=10, seed=seed), desired_dist={0: .5, 1: .5}, seed=seed)
    raise ValueError(name)


def toD(r):
    return dict(enumerate(r.tolist()))


def n_trees(m):
    m = getattr(m, "classifier", m)
    try: return len(m)
    except TypeError: return 1


def drifts(m):
    m = getattr(m, "classifier", m)
    t = getattr(m, "_drift_tracker", None)
    return sum(t.values()) if t is not None else 0


def load(ds, stage, tag, limit=None):
    d = np.load(f"{RES[ds]}/feats/{stage}{tag}.npz")
    Ftr, Fte, ytr, yte = d["Ftr"], d["Fte"], d["ytr"], d["yte"]
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    rec = d["rec"] if "rec" in d.files else None
    if limit: Ftr, ytr, Fte, yte = Ftr[:limit], ytr[:limit], Fte[:limit], yte[:limit]
    return ((Ftr - mu) / sd).astype(np.float64), ytr, ((Fte - mu) / sd).astype(np.float64), yte, rec


def patient_ids(n):
    import wfdb
    codes, ids = set("NLRejAaJSVEF"), []
    for r in DS2:
        a = wfdb.rdann(f"mitdb/{r}", "atr"); L = wfdb.rdheader(f"mitdb/{r}").sig_len
        ids += [r] * sum(1 for s, c in zip(a.sample, a.symbol) if c in codes and 144 <= s < L - 216)
    assert len(ids) == n
    return np.array(ids)


def run(name, ds, stage, model, seed=42, tag="", mode="normal", arg=0, limit=None):
    Ftr, ytr, Fte, yte, rec = load(ds, stage, tag, limit)
    n_all = len(ytr) + len(yte)
    every = max(200, n_all // 200)
    mem, trees_, ev = [], [], []
    # 1) initial learning (the trained state is cached: several stream conditions start from exactly the same forest)
    ck = f"{CACHE}/{ds}_{stage}{tag}_{model}_s{seed}.pkl"
    if limit is None and os.path.exists(ck):
        m, tlearn, mem, trees_, ev = pickle.load(open(ck, "rb"))
    else:
        m = make(model, seed)
        if model == "late": m.active = False
        tlearn, prev = 0.0, 0
        for i in range(len(ytr)):
            x, yy = toD(Ftr[i]), int(ytr[i])
            t = time.perf_counter(); m.learn_one(x, yy); tlearn += time.perf_counter() - t
            k = drifts(m)
            if k > prev: ev.append(i + 1)
            prev = k
            if (i + 1) % every == 0:
                mem.append(m._raw_memory_usage / 1e6); trees_.append(n_trees(m))
        if limit is None and ds == "mitdb" and model in ("base", "drc", "drc7", "arf3") and seed == 42:
            os.makedirs(CACHE, exist_ok=True)
            with open(ck + ".tmp", "wb") as f: pickle.dump((m, tlearn, mem, trees_, ev), f)
            os.replace(ck + ".tmp", ck)
    n0 = len(ytr)
    if model == "once": m.active = False
    if model == "late": m.active = True
    order = np.arange(len(yte))
    if mode == "order":                                   # random order of the patients, beats stay chronological
        ids = patient_ids(len(yte))
        order = np.concatenate([np.flatnonzero(ids == p) for p in np.random.default_rng(arg).permutation(DS2)])
    if mode == "shift":                                   # controlled abrupt change of the 20 most discriminative features
        gap = np.abs(Ftr[ytr == 1].mean(0) - Ftr[ytr == 0].mean(0))
        top = np.argsort(-gap)[:20]
        Fte = Fte.copy(); Fte[arg:, top] = -Fte[arg:, np.roll(top, 7)]
    if mode == "shiftall":                                # stronger change: all features permuted and sign-flipped
        perm = np.random.default_rng(1).permutation(Fte.shape[1])
        Fte = Fte.copy(); Fte[arg:] = -Fte[arg:][:, perm]
    # 2) stream
    pred, prob = np.zeros(len(yte), dtype=np.int8), np.zeros(len(yte), dtype=np.float32)
    tp, tl = np.zeros(len(yte), dtype=np.float32), np.zeros(len(yte), dtype=np.float32)
    wait, rng, prev, nl = collections.deque(), np.random.default_rng(0), drifts(m), 0
    for k, j in enumerate(order):
        x, yy = toD(Fte[j]), int(yte[j])
        t = time.perf_counter(); p = m.predict_proba_one(x); tp[k] = time.perf_counter() - t
        prob[k] = p.get(1, 0.0); pred[k] = int(max(p, key=p.get) == 1) if p else 0
        if mode == "frozen" or yy < 0: continue             # yy < 0: false detection of the beat detector (no label)
        if mode == "delay":
            wait.append((x, yy))
            if len(wait) <= arg: continue
            x, yy = wait.popleft()
        if mode == "missing" and rng.random() < arg: continue
        t = time.perf_counter(); m.learn_one(x, yy); tl[k] = time.perf_counter() - t; nl += 1
        q = drifts(m)
        if q > prev: ev.append(n0 + k + 1)
        prev = q
        if (n0 + k + 1) % every == 0:
            mem.append(m._raw_memory_usage / 1e6); trees_.append(n_trees(m))
    mem.append(m._raw_memory_usage / 1e6); trees_.append(n_trees(m))
    y = yte[order]
    n_false, n_false_alert = int((y < 0).sum()), int(((y < 0) & (pred == 1)).sum())
    TP, FP = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    FN, TN = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    ms = (tp + tl) * 1e3
    R = dict(name=name, ds=ds, stage=stage, model=model, seed=seed, tag=tag, mode=mode, arg=arg, n=int((y >= 0).sum()),
             n_false_det=n_false, n_false_det_alert=n_false_alert, acc=float((pred == y)[y >= 0].mean()), TP=TP, FP=FP, FN=FN, TN=TN, labels_used=nl,
             t_learn=tlearn, t_stream=float(tp.sum() + tl.sum()), mem_mean=float(np.mean(mem)), mem_peak=float(np.max(mem)),
             trees_final=trees_[-1], trees_mean=float(np.mean(trees_)), n_drift_train=sum(e <= n0 for e in ev),
             n_drift_stream=sum(e > n0 for e in ev), prune_log=[list(map(int, q)) for q in getattr(m, "prune_log", [])],
             ms_median=float(np.median(ms)), ms_p95=float(np.percentile(ms, 95)), ms_p99=float(np.percentile(ms, 99)))
    if limit is None:
        os.makedirs(OUT, exist_ok=True)
        np.savez_compressed(f"{OUT}/{name}.tmp.npz", pred=pred, prob=prob, y=y.astype(np.int8), order=order, ms=ms,
                            trees=np.array(trees_), mem=np.array(mem), drift=np.array(ev), n_train=n0)
        os.replace(f"{OUT}/{name}.tmp.npz", f"{OUT}/{name}.npz")
        json.dump(R, open(f"{OUT}/{name}.json.tmp", "w"))
        os.replace(f"{OUT}/{name}.json.tmp", f"{OUT}/{name}.json")
    return R


def plan():
    J = []
    add = lambda g, name, **k: J.append((g, name, k))
    COMP = ("adwinbag", "hat", "arf_os", "srp", "levbag")
    PR = ("base", "drc", "drc7", "arf3", "random", "accuracy", "classrank", "once", "late")
    for st in ("prep", "raw"):                                                           # A: pruning rules, seed 42
        for m in PR: add("A", f"mitdb_{st}_{m}_s42", ds="mitdb", stage=st, model=m)
    for m in ("base", "drc", "drc7"):                                                    # B: label availability
        for mode, a in (("frozen", 0), ("delay", 72), ("delay", 360), ("delay", 2160), ("missing", .5), ("missing", .9)):
            add("B", f"mitdb_prep_{m}_{mode}{a}", ds="mitdb", stage="prep", model=m, mode=mode, arg=a)
    for m in ("base", "drc", "drc7", "arf3"):                                            # C: controlled change
        add("C", f"mitdb_prep_{m}_shift", ds="mitdb", stage="prep", model=m, mode="shift", arg=25000)
        add("C2", f"mitdb_prep_{m}_shiftall", ds="mitdb", stage="prep", model=m, mode="shiftall", arg=25000)
        add("C3", f"mitdb_prep_{m}_shiftall26k", ds="mitdb", stage="prep", model=m, mode="shiftall", arg=26000)
    for s in (1, 2, 3):                                                                  # D: patient order
        for m in ("base", "drc", "drc7"):
            add("D", f"mitdb_prep_{m}_order{s}", ds="mitdb", stage="prep", model=m, mode="order", arg=s)
    for m in COMP:                                                                       # E: stream comparators
        for st in ("prep", "raw"): add("E", f"mitdb_{st}_{m}_s42", ds="mitdb", stage=st, model=m)
    for s in (1, 2, 3, 4):                                                               # F: forest seeds
        for m in ("drc", "arf3", "random", "accuracy", "classrank", "drc7", "base"):
            add("F", f"mitdb_prep_{m}_s{s}", ds="mitdb", stage="prep", model=m, seed=s)
    for st in ("prep", "raw"):                                                           # G: other datasets
        for m in COMP: add("G", f"ptbxl_{st}_{m}_s42", ds="ptbxl", stage=st, model=m)
        for ds in ("stress", "uci", "heartfail"):
            for m in COMP + (("random", "accuracy", "classrank", "once", "late") if ds == "stress" else ()):
                for f in range(1, 11):
                    add("G", f"{ds}_{st}_{m}_f{f}", ds=ds, stage=st, model=m, tag="" if f == 10 else f"_f{f}")
    for v in ("causal", "seed1", "seed2", "seed3"):                                      # H: new CNN runs (revision_cnn.py)
        if os.path.exists(f"results_mitdb/feats/prep_{v}.npz"):
            for m in ("base", "drc", "drc7"): add("H", f"mitdb_prep_{v}_{m}", ds="mitdb", stage="prep", model=m, tag=f"_{v}")
    return J


if __name__ == "__main__":
    cmd = sys.argv[1]
    J = plan()
    if cmd == "smoke":
        for m in sys.argv[2:] or ("base", "drc", "random", "accuracy", "classrank", "once", "late", "arf3", "hat", "adwinbag",
                                  "arf_os", "levbag", "srp"):
            N = int(os.environ.get("SMOKE", 1500)); r = run("smoke", "mitdb", "prep", m, limit=N)
            print(f"{m:10s} acc {r['acc']:.4f} trees {r['trees_final']} ms/sample learn {r['t_learn']/N*1e3:.2f} "
                  f"stream {r['t_stream']/N*1e3:.2f} mem {r['mem_mean']:.2f} prune {r['prune_log']}", flush=True)
        sys.exit()
    if len(sys.argv) > 2: J = [j for j in J if j[0] in sys.argv[2].split(",")]
    todo = [j for j in J if not os.path.exists(f"{OUT}/{j[1]}.json")]
    print(f"{len(J)} runs, {len(J) - len(todo)} finished, {len(todo)} to do", flush=True)
    if cmd == "all":
        for i, (g, name, k) in enumerate(todo, 1):
            t = time.time()
            try:
                r = run(name, **k)
                print(f"[{i}/{len(todo)}] {g} {name}: acc {r['acc']:.4f} FP {r['FP']} FN {r['FN']} trees {r['trees_final']} "
                      f"forest {r['t_learn'] + r['t_stream']:.0f}s total {time.time() - t:.0f}s", flush=True)
            except Exception as e:
                print(f"[{i}/{len(todo)}] {g} {name}: FAILED {type(e).__name__}: {e}", flush=True)
            gc.collect()
        print("QUEUE FINISHED", flush=True)
