import os
"""Analysis of results_revision (read-only). Usage: python analyze_rev.py <part>  part in mit|tab|misc"""
import json, os, sys, re, numpy as np
from scipy.stats import wilcoxon
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R = "results_revision"
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
J = lambda n: json.load(open(f"{R}/{n}.json"))
Z = lambda n: np.load(f"{R}/{n}.npz")
rng = np.random.default_rng(0)


def met(j):
    rec = j["TP"] / max(1, j["TP"] + j["FN"]); spec = j["TN"] / max(1, j["TN"] + j["FP"])
    return dict(acc=j["acc"], rec=rec, spec=spec, FP=j["FP"], FN=j["FN"], t=j["t_learn"] + j["t_stream"],
                ms=j["t_stream"] / j["n"] * 1e3, mem=j["mem_mean"], trees=j["trees_final"], tm=j["trees_mean"])


def line(name, j):
    m = met(j)
    return (f"{name:34s} acc {m['acc']*100:6.2f} rec {m['rec']*100:6.2f} spec {m['spec']*100:6.2f} FP {m['FP']:5d} FN {m['FN']:5d} "
            f"forest {m['t']:7.0f}s  ms/sample(stream) {m['ms']:6.2f} p95 {j['ms_p95']:6.2f}  mem {m['mem']:7.2f}MB  trees {m['trees']} (mean {m['tm']:.2f})"
            f"  drifts train/stream {j['n_drift_train']}/{j['n_drift_stream']}")


def patient_cmp(pa, pb, y, rid, B=5000):
    """a vs b: pooled diff, cluster bootstrap CI, Wilcoxon over patients, worse/better"""
    ca, cb = pa == y, pb == y
    da = np.array([ca[rid == p].mean() - cb[rid == p].mean() for p in DS2])
    idx = {p: np.where(rid == p)[0] for p in DS2}
    bs = []
    for _ in range(B):
        s = rng.choice(DS2, len(DS2), replace=True); ii = np.concatenate([idx[p] for p in s])
        bs.append(ca[ii].mean() - cb[ii].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    try: pw = wilcoxon(da).pvalue
    except ValueError: pw = float("nan")
    b01 = int((ca & ~cb).sum()); b10 = int((~ca & cb).sum())
    from scipy.stats import binomtest
    pm = binomtest(b01, b01 + b10).pvalue if b01 + b10 else 1.0
    return f"d {100*(ca.mean()-cb.mean()):+.2f} CI [{100*lo:+.2f},{100*hi:+.2f}] Wilcoxon p={pw:.3f} better/worse {int((da>0).sum())}/{int((da<0).sum())}  McNemar a-only {b01} b-only {b10} p={pm:.2g}"


def mit():
    rid = np.load("results_revision/analysis/rid.npy")
    print("=== A: pruning rules seed 42")
    for st in ("prep", "raw"):
        for m in ("base", "drc", "drc7", "arf3", "random", "accuracy", "classrank", "once", "late"):
            print(line(f"{st} {m}", J(f"mitdb_{st}_{m}_s42")))
    print("\n=== F: forest seeds (42,1,2,3,4) prep")
    S = {}
    for m in ("base", "drc7", "drc", "arf3", "random", "accuracy", "classrank"):
        a = [J(f"mitdb_prep_{m}_s{s}") for s in (42, 1, 2, 3, 4)]
        S[m] = np.array([x["acc"] for x in a])
        t = np.array([x["t_learn"] + x["t_stream"] for x in a]); fp = [x["FP"] for x in a]; fn = [x["FN"] for x in a]
        tr = [x["trees_final"] for x in a]
        print(f"{m:10s} acc {100*S[m].mean():.2f} ± {100*S[m].std(ddof=1):.2f}  per seed {' '.join(f'{100*v:.2f}' for v in S[m])}"
              f"  FP {np.mean(fp):.0f} FN {np.mean(fn):.0f} time {t.mean():.0f}±{t.std(ddof=1):.0f}s trees {tr}")
    for m in ("random", "accuracy", "classrank", "arf3"):
        d = S["drc"] - S[m]
        print(f"drc - {m:9s}: per seed {' '.join(f'{100*v:+.2f}' for v in d)}  mean {100*d.mean():+.2f}  drc better in {(d>0).sum()}/5")
    # pooled over seeds, patient-level for drc vs random/accuracy
    y = Z("mitdb_prep_drc_s42")["y"]
    for m in ("random", "accuracy", "classrank", "arf3"):
        pa = np.concatenate([Z(f"mitdb_prep_drc_s{s}")["pred"] for s in (42, 1, 2, 3, 4)])
        pb = np.concatenate([Z(f"mitdb_prep_{m}_s{s}")["pred"] for s in (42, 1, 2, 3, 4)])
        yy = np.tile(y, 5); rr = np.tile(rid, 5)
        print(f"  pooled 5 seeds drc vs {m:9s}: " + patient_cmp(pa, pb, yy, rr, B=2000))
    print("\n=== E: comparators vs CIRF (base) on MIT-BIH")
    for st in ("prep", "raw"):
        b = Z(f"mitdb_{st}_base_s42"); y = b["y"]; assert (b["order"] == np.arange(len(y))).all()
        print(line(f"{st} CIRF(base)", J(f"mitdb_{st}_base_s42")))
        for m in ("adwinbag", "hat", "arf_os", "srp", "levbag"):
            print(line(f"{st} {m}", J(f"mitdb_{st}_{m}_s42")))
            print("     vs CIRF: " + patient_cmp(Z(f"mitdb_{st}_{m}_s42")["pred"], b["pred"], y, rid))
    print("\n=== B: label availability (prep)")
    for m in ("base", "drc7", "drc"):
        for c in ("s42", "frozen0", "delay72", "delay360", "delay2160", "missing0.5", "missing0.9"):
            print(line(f"{m} {c}", J(f"mitdb_prep_{m}_{c}")) + f"  labels {J(f'mitdb_prep_{m}_{c}')['labels_used']}")
    print("\n=== C: controlled change at test sample 25,000")
    for m in ("base", "drc7", "drc", "arf3"):
        z = Z(f"mitdb_prep_{m}_shift"); c = z["pred"] == z["y"]; z0 = Z(f"mitdb_prep_{m}_s42"); c0 = z0["pred"] == z0["y"]
        seg = [(20000, 25000), (25000, 25500), (25500, 26000), (26000, 27000), (27000, 30000), (30000, 35000), (35000, len(c))]
        s = "  ".join(f"[{a}-{b}) {100*c[a:b].mean():.1f}/{100*c0[a:b].mean():.1f}" for a, b in seg)
        # beats to recover: first k after which rolling 500 acc >= 0.95*pre-change level of unshifted run
        roll = np.convolve(c[25000:].astype(float), np.ones(500) / 500, "valid")
        ref = c0[25000:].astype(float); rref = np.convolve(ref, np.ones(500) / 500, "valid")
        rec = np.argmax(roll >= rref - 0.01) if (roll >= rref - 0.01).any() else -1
        j = J(f"mitdb_prep_{m}_shift")
        dr = z["drift"]; n0 = int(z["n_train"]); post = dr[(dr > n0 + 25000)] - n0 - 25000
        print(f"{m:5s} total {100*j['acc']:.2f} (no shift {100*J(f'mitdb_prep_{m}_s42')['acc']:.2f})  shifted/unshifted: {s}\n"
              f"      within 1 point of unshifted rolling-500 acc after {rec} beats; drift detections in first 2000 beats after change {int((post<2000).sum())}, first at {post[:1]}")
    print("\n=== D: patient order")
    for m in ("base", "drc7", "drc"):
        a = [J(f"mitdb_prep_{m}_s42")["acc"]] + [J(f"mitdb_prep_{m}_order{s}")["acc"] for s in (1, 2, 3)]
        print(f"{m:5s} original {100*a[0]:.2f}  orders {' '.join(f'{100*v:.2f}' for v in a[1:])}  mean(all4) {100*np.mean(a):.2f} ± {100*np.std(a, ddof=1):.2f}")
    print("\n=== H: new CNN runs")
    for v in ("causal", "seed1", "seed2", "seed3"):
        for m in ("base", "drc7", "drc"):
            j = J(f"mitdb_prep_{v}_{m}")
            print(line(f"{v} {m}", j) + f"  n {j['n']} falsedet {j['n_false_det']} alerted {j['n_false_det_alert']}")
    for m in ("base", "drc7", "drc"):
        a = [J(f"mitdb_prep_{m}_s42")["acc"]] + [J(f"mitdb_prep_seed{s}_{m}")["acc"] for s in (1, 2, 3)]
        print(f"CNN seeds {m:5s}: {' '.join(f'{100*v:.2f}' for v in a)}  mean {100*np.mean(a):.2f} ± {100*np.std(a, ddof=1):.2f}")
    print("detector:", json.load(open(f"{R}/causal_detector.json")))
    print("latency:", json.load(open(f"{R}/latency.json")))
    print("\n=== drift events around patient transitions (base prep, stream)")
    z = Z("mitdb_prep_base_s42"); n0 = int(z["n_train"]); dr = z["drift"]; dr = dr[dr > n0] - n0 - 1
    starts = np.array([np.argmax(rid == p) for p in DS2[1:]])
    near = sum(((d - starts >= 0) & (d - starts < 500)).any() for d in dr)
    exp = len(dr) * len(starts) * 500 / len(rid)
    print(f"stream drift detections {len(dr)}; within 500 beats after a patient change {near} (expected by chance {exp:.1f})")
    c = z["pred"] == z["y"]
    f = [c[s:s + 300].mean() for s in [0] + list(starts)]; l = [c[s + 300:e].mean() for s, e in zip([0] + list(starts), list(starts) + [len(c)])]
    print(f"accuracy first 300 beats of each patient {100*np.mean(f):.2f} vs rest {100*np.mean(l):.2f}; Wilcoxon p={wilcoxon(np.array(l)-np.array(f)).pvalue:.3f}")


def tab():
    RES = {"ptbxl": "results", "stress": "results_stress", "uci": "results_uci", "heartfail": "results_heartfail"}

    def old(ds, m, st, f):
        suf = "" if f == 10 else f"_f{f}"
        if ds == "ptbxl": suf = ""
        txt = open(f"{RES[ds]}/prune/{m}_{st}{suf}.txt").read()
        g = lambda k: float(re.search(k + r"[^:]*:\s*([-\d.]+)", txt).group(1))
        return dict(acc=g("Stream Accuracy"), t=g("IRF Time"), n=int(g("Test samples")), mem=g("Memory Mean"),
                    pred=np.load(f"{RES[ds]}/prune/{m}_{st}{suf}.npz")["pred"])
    for st in ("prep", "raw"):
        b = old("ptbxl", "base", st, 10); d = old("ptbxl", "drc", st, 10)
        y = Z(f"ptbxl_{st}_srp_s42")["y"]
        print(f"\n=== PTB-XL {st}: CIRF acc {100*b['acc']:.2f} time {b['t']:.0f}s ms/sample {b['t']/ (b['n']) *1e3:.1f}(incl. train) | CIRF-DP {100*d['acc']:.2f} {d['t']:.0f}s")
        assert len(y) == len(b["pred"])
        for m in ("adwinbag", "hat", "arf_os", "srp", "levbag"):
            j = J(f"ptbxl_{st}_{m}_s42"); p = Z(f"ptbxl_{st}_{m}_s42")["pred"]
            ca, cb = p == y, b["pred"] == y
            b01, b10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
            from scipy.stats import binomtest
            print(line(m, j) + f"   McNemar vs CIRF {m}-only {b01} CIRF-only {b10} p={binomtest(b01, b01+b10).pvalue:.2g}")
    for ds in ("stress", "uci", "heartfail"):
        for st in ("prep", "raw"):
            print(f"\n=== {ds} {st} (10 folds, mean ± SD, Wilcoxon vs CIRF over folds)")
            ref = {m: [old(ds, m, st, f) for f in range(1, 11)] for m in ("base", "drc")}
            for m, L in ref.items():
                a = np.array([x["acc"] for x in L]); t = np.array([x["t"] for x in L])
                print(f"  CIRF-{m:9s} acc {100*a.mean():6.2f} ± {100*a.std(ddof=1):5.2f}  time {t.mean():6.2f}s")
            A0 = np.array([x["acc"] for x in ref["base"]]); D0 = np.array([x["acc"] for x in ref["drc"]])
            ms = ("adwinbag", "hat", "arf_os", "srp", "levbag") + (("random", "accuracy", "classrank", "once", "late") if ds == "stress" else ())
            for m in ms:
                L = [J(f"{ds}_{st}_{m}_f{f}") for f in range(1, 11)]
                a = np.array([x["acc"] for x in L]); t = np.array([x["t_learn"] + x["t_stream"] for x in L])
                rec = np.array([x["TP"] / max(1, x["TP"] + x["FN"]) for x in L]); mem = np.mean([x["mem_mean"] for x in L])
                refa = D0 if m in ("random", "accuracy", "classrank", "once", "late") else A0
                try: p = wilcoxon(a - refa).pvalue
                except ValueError: p = float("nan")
                print(f"  {m:14s} acc {100*a.mean():6.2f} ± {100*a.std(ddof=1):5.2f}  recall {100*rec.mean():6.2f} time {t.mean():7.2f}s mem {mem:6.2f}MB"
                      f"  vs {'CIRF-DP' if refa is D0 else 'CIRF'}: mean diff {100*(a-refa).mean():+.2f} p={p:.3f} trees {[x['trees_final'] for x in L]}")


def misc():
    print("=== validation accuracy prep vs raw (base and drc), from saved Val Accuracy")
    RES = {"ptbxl": "results", "mitdb": "results_mitdb", "stress": "results_stress", "uci": "results_uci", "heartfail": "results_heartfail"}
    for ds, d in RES.items():
        for m in ("base", "drc"):
            v = {}
            for st in ("prep", "raw"):
                fs = [f"{d}/prune/{m}_{st}.txt"] + ([f"{d}/prune/{m}_{st}_f{f}.txt" for f in range(1, 10)] if ds in ("stress", "uci", "heartfail") else [])
                va = [float(re.search(r"Val Accuracy:\s*([\d.]+)", open(f).read()).group(1)) for f in fs]
                sa = [float(re.search(r"Stream Accuracy:\s*([\d.]+)", open(f).read()).group(1)) for f in fs]
                v[st] = (np.mean(va), np.mean(sa), len(fs))
            pick = "prep" if v["prep"][0] >= v["raw"][0] else "raw"
            print(f"{ds:9s} {m:4s} val prep {100*v['prep'][0]:.2f} raw {100*v['raw'][0]:.2f} -> pick {pick}; stream prep {100*v['prep'][1]:.2f} raw {100*v['raw'][1]:.2f} (n files {v['prep'][2]})")


{"mit": mit, "tab": tab, "misc": misc}[sys.argv[1]]()
