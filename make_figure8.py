import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R = "results_revision"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
rid = np.load("results_revision/analysis/rid.npy")
starts = [int(np.argmax(rid == p)) for p in dict.fromkeys(rid)][1:]
W = 500
fig, ax = plt.subplots(figsize=(10, 3.9))
for s in starts: ax.axvline(s, color="#d0d0d0", lw=0.8, zorder=0)
for name, lab, col, lw in (("mitdb_prep_base_s42", "Immediate labels", "#1f3b73", 1.4),
                           ("mitdb_prep_base_delay360", "Labels delayed by 360 beats", "#d9822b", 1.1),
                           ("mitdb_prep_base_frozen0", "No update (static forest)", "#7f7f7f", 1.1)):
    z = np.load(f"{R}/{name}.npz"); ok = (z["pred"] == z["y"]).astype(float)
    r = np.convolve(ok, np.ones(W) / W, "valid") * 100
    ax.plot(np.arange(W, len(ok) + 1), r, color=col, lw=lw, label=lab)
z = np.load(f"{R}/mitdb_prep_base_s42.npz"); n0 = int(z["n_train"]); d = z["drift"]; d = d[d > n0] - n0
ax.plot(d, np.full(len(d), 23), "|", color="#c0392b", ms=9, mew=1.1, label="Drift confirmed (immediate labels)")
ax.set_ylim(20, 101); ax.set_xlim(0, len(rid))
ax.set_xlabel("Beats of the DS2 test stream (grey lines: transitions between the 22 patients)")
ax.set_ylabel(f"Rolling accuracy (%), window {W}")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=9.5, ncol=4)
fig.tight_layout()
out = "results_revision/analysis/Figure8_rolling_accuracy.png"
fig.savefig(out, dpi=300); print(out)

