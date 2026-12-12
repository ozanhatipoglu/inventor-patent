import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
import fig_style

fig_style.apply()
df = pd.read_csv("d6_threshold_map.csv")
ks = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]
cols = [cm.viridis(x) for x in np.linspace(0.05, 0.72, len(ks))]
marks = ["o", "s", "D", "^", "v", "P"]
XINF, XBREAK = 70.0, 35.0
fig, axes = plt.subplots(1, 3, figsize=(fig_style.WIDTH, 2.75), sharey=True)
for ax, th in zip(axes, (8.7, 15.0, 21.0)):
    d = df[df.theta == th]; ib = d.iota_bar.iloc[0]
    ax.axhspan(0.9, 1.0, color="0.96", lw=0, zorder=0)
    ax.axhline(1.0, color="0.35", lw=0.8, ls=(0, (4, 2)), zorder=1)
    for k, c, mk in zip(ks, cols, marks):
        r = d[d.k == k].sort_values("eta"); fin = r[r.eta < 1e7]; inf = r[r.eta > 1e7]
        ax.plot(fin.eta, fin.ratio, color=c, lw=1.3, marker=mk, ms=3.0, mew=0, label=f"${k:g}$", zorder=3)
        ax.plot([XINF] * len(inf), inf.ratio, color=c, marker=mk, ms=3.6, mew=0, ls="none", zorder=3)
    ax.set_xscale("log"); ax.set_xticks([0.05, 0.2, 1, 5, 20, XINF])
    ax.set_xticklabels(["$0.05$", "$0.2$", "$1$", "$5$", "$20$", r"$\infty$"]); ax.minorticks_off()
    ax.set_xlim(0.038, 110); ax.set_ylim(0.9, 2.0); ax.set_yticks([1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
    for x in (XBREAK / 1.08, XBREAK * 1.08):
        ax.plot([x / 1.04, x * 1.04], [0.885, 0.915], color="0.3", lw=0.7, clip_on=False, zorder=5)
    ax.set_title(fr"$\theta={th:g}$,  $\bar s_M={100*ib:.1f}\%$")
    ax.set_xlabel(r"arrival rate of AI ideas, $\eta$")
axes[0].set_ylabel(r"$\hat s_M/\bar s_M$")
axes[0].text(0.045, 0.975, "closed form", fontsize=7.5, color="0.3", ha="left", va="top")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.02), handlelength=1.8, columnspacing=1.2,
           title=r"cost of validation $k$, as a share of the cost of a draw")
fig.subplots_adjust(wspace=0.1, bottom=0.33, top=0.9)
fig.savefig("threshold_map.pdf"); fig.savefig("threshold_map.png", dpi=200)
