"""
prune_arf.py — Incremental Random Forest with dynamic tree pruning based on a diversity/redundancy check
(Dynamic Tree Pruning with Diversity and Redundancy Check, DRC)

Idea:
  - Each tree's predictions (probability of class 1) and correctness are stored in a sliding window of the last W samples.
  - Every K samples, the Pearson correlation between the predictions of each pair of trees in the window is computed (redundancy check).
  - If the correlation >= corr_tau (the two trees give almost the same outputs), the tree with the lower recent accuracy in the window is removed,
    so diverse trees are kept and time and memory are reduced.
  - Warm-up period: a tree is checked only after it has learned from at least `warmup` samples (since its start or since its replacement
    after drift). Without it, at the first check all trees are untrained and give the same answer, so they are removed as duplicates (seen in the first experiment).
  - A tree must have split (more than one leaf): a single-leaf tree only outputs the majority-class proportion, so any two such trees
    agree automatically without being true duplicates (seen in MIT-BIH: the first 1000 beats come from one patient with only two abnormal beats).
  - The forest never goes below min_models trees, so voting remains an ensemble.
  - The threshold is named corr_tau (not tau, because tau is an internal ARF setting for tree growth).
  - The stored prediction is the same one ARF already computes during learning, so no extra prediction is added.
  - A tree replaced after drift detection starts a new window.
All other ARF behaviour (Poisson bagging, drift detection, background trees, weighted voting) is exactly the same:
  with corr_tau > 1 (no pruning) the predictions are 100% identical to river's ARFClassifier with the same seed.
"""
import collections
import numpy as np
from river import forest, metrics
from river.utils.random import poisson


class DRCPrunedARF(forest.ARFClassifier):
    def __init__(self, n_models=10, window=200, check_every=200, corr_tau=0.95, min_models=3, warmup=1000, seed=None, **kw):
        super().__init__(n_models=n_models, seed=seed, **kw)
        self.window = window
        self.check_every = check_every
        self.corr_tau = corr_tau
        self.min_models = min_models
        self.warmup = warmup
        self._seen = 0
        self._buf_p, self._buf_c, self._ids, self._age = [], [], [], []
        self.n_pruned = 0
        self.prune_log = []          # (sample, number of trees after pruning)
        self.corr_log = []           # mean correlation between trees at each check (lower = more diversity)

    def _sync_buffers(self):
        """New window for any new tree (start or replacement after drift)"""
        while len(self._ids) < len(self.data):
            self._buf_p.append(collections.deque(maxlen=self.window))
            self._buf_c.append(collections.deque(maxlen=self.window))
            self._ids.append(None)
            self._age.append(0)
        for i, m in enumerate(self.data):
            if self._ids[i] is not m:
                self._ids[i] = m
                self._buf_p[i].clear(); self._buf_c[i].clear()
                self._age[i] = 0

    def learn_one(self, x, y, **kwargs):
        if len(self) == 0:
            self._init_ensemble(sorted(x.keys()))
        self._sync_buffers()

        # exactly the same loop as BaseForest.learn_one, also recording each tree's prediction
        for i, model in enumerate(self):
            proba = model.predict_proba_one(x)
            y_pred = max(proba, key=proba.get) if proba else None
            self._buf_p[i].append(proba.get(1, 0.0))
            self._buf_c[i].append(y_pred == y)
            self._age[i] += 1

            self._metrics[i].update(
                y_true=y,
                y_pred=(proba if isinstance(self.metric, metrics.base.ClassificationMetric)
                        and not self.metric.requires_labels else y_pred),
            )
            k = poisson(rate=self.lambda_value, rng=self._rng)
            if k > 0:
                if not self._warning_detection_disabled and self._background[i] is not None:
                    self._background[i].learn_one(x=x, y=y, w=k)
                model.learn_one(x=x, y=y, w=k)
                drift_input = None
                if not self._warning_detection_disabled:
                    drift_input = self._drift_detector_input(i, y, y_pred)
                    self._warning_detectors[i].update(drift_input)
                    if self._warning_detectors[i].drift_detected:
                        self._background[i] = self._new_base_model()
                        self._warning_detectors[i] = self.warning_detector.clone()
                        self._warning_tracker[i] += 1
                if not self._drift_detection_disabled:
                    drift_input = drift_input if drift_input is not None else self._drift_detector_input(i, y, y_pred)
                    self._drift_detectors[i].update(drift_input)
                    if self._drift_detectors[i].drift_detected:
                        if not self._warning_detection_disabled and self._background[i] is not None:
                            self.data[i] = self._background[i]
                            self._background[i] = None
                            self._warning_detectors[i] = self.warning_detector.clone()
                            self._drift_detectors[i] = self.drift_detector.clone()
                            self._metrics[i] = self.metric.clone()
                        else:
                            self.data[i] = self._new_base_model()
                            self._drift_detectors[i] = self.drift_detector.clone()
                            self._metrics[i] = self.metric.clone()
                        self._drift_tracker[i] += 1

        self._seen += 1
        if self._seen % self.check_every == 0:
            self._sync_buffers()
            self._prune()

    # ------------------------------------------------------------------ diversity/redundancy check + pruning
    def _prune(self):
        full = [i for i in range(len(self)) if len(self._buf_p[i]) == self.window and self._age[i] >= self.warmup
                and self.data[i].n_leaves > 1]
        if len(full) < 2:
            return
        P = np.array([self._buf_p[i] for i in full], dtype=float)
        acc = np.array([np.mean(self._buf_c[i]) for i in full])
        sd = P.std(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.corrcoef(P)
        for a in range(len(full)):           # tree with constant predictions: correlation undefined
            for b in range(len(full)):
                if sd[a] == 0 or sd[b] == 0:
                    C[a, b] = 1.0 if np.allclose(P[a], P[b]) else 0.0
        iu = np.triu_indices(len(full), 1)
        self.corr_log.append((self._seen, float(np.mean(C[iu]))))
        if self.corr_tau > 1:
            return
        pairs = sorted(((C[a, b], a, b) for a, b in zip(*iu) if C[a, b] >= self.corr_tau), reverse=True)
        removed = set()
        for _, a, b in pairs:
            if len(self) - len(removed) <= self.min_models:
                break
            if a in removed or b in removed:
                continue
            removed.add(a if acc[a] < acc[b] else b)    # equal accuracy: remove the later tree
        for j in sorted((full[r] for r in removed), reverse=True):
            self._remove(j)
        if removed:
            self.n_pruned += len(removed)
            self.prune_log.append((self._seen, len(self)))

    def _remove(self, i):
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
