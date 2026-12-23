import os, numpy as np, wfdb
from scipy.stats import wilcoxon
os.chdir(os.path.dirname(os.path.abspath(__file__)))
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
AAMI = {**{s: 0 for s in "NLRej"}, **{s: 1 for s in "AaJSVEF"}}
PRE, POST = 144, 216
rid = []
for rec in DS2:
    h = wfdb.rdheader(f"mitdb/{rec}"); L = h.sig_len
    ann = wfdb.rdann(f"mitdb/{rec}", "atr")
    n = sum(1 for s, sym in zip(ann.sample, ann.symbol) if sym in AAMI and PRE <= s < L - POST)
    rid += [rec] * n
rid = np.array(rid)
rng = np.random.default_rng(0)
for st in ("raw", "prep"):
    y = np.load(f"results_mitdb/feats/{st}.npz")["yte"]
    assert len(y) == len(rid), (len(y), len(rid))
    P = {m: np.load(f"results_mitdb/prune/{m}_{st}.npz")["pred"] for m in ("base", "drc", "drc_min5", "drc_min7", "arf3")}
    print(f"===== {st}  N={len(y)} patients={len(DS2)}")
    pats = DS2
    for m in ("drc", "drc_min5", "drc_min7", "arf3"):
        cb = (P["base"] == y); co = (P[m] == y)
        da = np.array([co[rid == p].mean() - cb[rid == p].mean() for p in pats])
        # patient-level recall difference (patients with abnormal beats only)
        dr = []
        for p in pats:
            k = (rid == p) & (y == 1)
            if k.sum() >= 1: dr.append((P[m][k] == 1).mean() - (P["base"][k] == 1).mean())
        dr = np.array(dr)
        # cluster bootstrap of pooled accuracy difference
        idx = {p: np.where(rid == p)[0] for p in pats}
        bs = []
        for _ in range(5000):
            s = rng.choice(pats, len(pats), replace=True)
            ii = np.concatenate([idx[p] for p in s])
            bs.append(co[ii].mean() - cb[ii].mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        d = co.mean() - cb.mean()
        try: pw = wilcoxon(da).pvalue
        except Exception: pw = float("nan")
        worse = (da < 0).sum(); better = (da > 0).sum()
        # pooled recall/FP
        rec_b = (P["base"][y == 1] == 1).mean(); rec_m = (P[m][y == 1] == 1).mean()
        fp_b = ((P["base"] == 1) & (y == 0)).sum(); fp_m = ((P[m] == 1) & (y == 0)).sum()
        print(f"{m:9s} dAcc {d*100:+.2f} pts  clusterCI [{lo*100:+.2f},{hi*100:+.2f}]  Wilcoxon(22 pats) p={pw:.3f}  worse/better/equal {worse}/{better}/{22-worse-better}"
              f"  median dRecall/patient {np.median(dr)*100:+.2f} (n={len(dr)})  recall {rec_b:.4f}->{rec_m:.4f}  FP {fp_b}->{fp_m}")
    # within-patient adaptation: first 300 beats vs rest, base streaming
    c = (P["base"] == y)
    f = []; r = []
    for p in pats:
        k = np.where(rid == p)[0]
        f.append(c[k[:300]].mean()); r.append(c[k[300:]].mean())
    f, r = np.array(f), np.array(r)
    print(f"base first-300 beats mean acc {f.mean():.4f}  later {r.mean():.4f}  wilcoxon p={wilcoxon(r - f).pvalue:.3f}  later>first in {(r>f).sum()}/22")
    print("per-patient base acc:", " ".join(f"{p}:{c[rid==p].mean():.3f}" for p in pats))
np.save("results_revision/analysis/rid.npy", rid)
