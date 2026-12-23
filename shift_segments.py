import os, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R = "results_revision"
for kind in ("shift", "shiftall"):
    print("==", kind)
    for m in ("base", "drc7", "drc", "arf3"):
        z = np.load(f"{R}/mitdb_prep_{m}_{kind}.npz"); c = z["pred"] == z["y"]
        z0 = np.load(f"{R}/mitdb_prep_{m}_s42.npz"); c0 = z0["pred"] == z0["y"]
        segs = [(24000, 25000), (25000, 25100), (25100, 25200), (25200, 25500), (25500, 26000), (26000, 27000), (27000, 30000), (30000, 49681)]
        print(m, " ".join(f"[{a}-{b}) {100*c[a:b].mean():.1f}/{100*c0[a:b].mean():.1f}" for a, b in segs))
        n0 = int(z["n_train"]); d = z["drift"]; d = d[d > n0 + 25000] - n0 - 25000
        y = z["y"][25000:25500]; p = z["pred"][25000:25500]
        print("   drift after change first:", d[:6], " abnormal beats in first 500:", int((y == 1).sum()), "recall there", (p[y == 1] == 1).mean() if (y == 1).any() else None,
              " recall unshifted", (z0["pred"][25000:25500][y == 1] == 1).mean() if (y == 1).any() else None)
