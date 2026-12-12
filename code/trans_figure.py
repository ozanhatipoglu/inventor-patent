import warnings, numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import fig_style
warnings.filterwarnings("ignore")
from aipatent_trans import transition
from trans_tables import setup, cals_all
fig_style.apply()
fig, axes = plt.subplots(1, 2, figsize=(fig_style.WIDTH, 2.7), sharey=False)
styles = {0.5: (0, (1, 1.5)), 1.0: (0, (5, 2)), 2.0: "solid"}
colors = {0.5: cm.viridis(0.62), 1.0: cm.viridis(0.36), 2.0: cm.viridis(0.05)}
for ax, (tag, q), title in zip(axes, (cals_all[0], cals_all[1]), ("Baseline ($\\theta=\\beta=4$, $n=0.02$)", "Growth-matching ($\\theta=15$, $\\beta=2/3$, $n=0.01$)")):
    for phi in (0.5, 1.0, 2.0):
        io, sN, SO, SE = setup(q, phi); r = transition(S0=SE, S1=SO, **q)
        t = np.linspace(0, 150, 3001); y = r["dense"](t)
        from aipatent_trans import _index
        w = _index(y[0], y[1], y[2], y[3], r["P"])[0]; rel = (w - r["old"]["W"]) / r["gap"]
        ax.plot(t, rel, color=colors[phi], lw=1.5, ls=styles[phi], label=f"${phi:g}$")
        half = t[np.argmax(rel >= 0.5)]; print(f"{tag}, phi={phi}: impact {rel[0]:+.2f} of the gap; half the gap closed at year {half:.1f}; at 25y {np.interp(25, t, rel):.2f}, 50y {np.interp(50, t, rel):.2f}, 100y {np.interp(100, t, rel):.2f}; welfare share {r['G']/r['gap']:.2f}")
    ax.axhline(1, color="0.6", lw=0.6); ax.axhline(0, color="0.6", lw=0.6)
    ax.set_title(title); ax.set_xlabel("years since the switch"); ax.set_xlim(0, 60 if ax is axes[0] else 150)
    below = ax is axes[0]
    ax.text(ax.get_xlim()[1] * 0.99, 0.94 if below else 1.02, "long-run gap", ha="right", va="top" if below else "bottom", fontsize=7.5, color="0.3")
axes[0].set_ylabel("consumption gain, share of long-run gap"); axes[0].set_ylim(-3.0, 1.35); axes[1].set_ylim(-0.1, 1.15)
axes[1].legend(title="AI reach\n(typical improvements)", loc="center right", bbox_to_anchor=(1.0, 0.42), handlelength=2.6)
fig.tight_layout(w_pad=1.5); fig.savefig("trans_figure.pdf"); fig.savefig("trans_figure.png", dpi=200)
for tag_q in (cals_all[0], cals_all[1]):
    tag, q = tag_q
    for phi in (0.5, 1.0, 2.0):
        io, sN, SO, SE = setup(q, phi); r = transition(S0=SE, S1=SO, **q)
        t = np.linspace(0, 150, 30001); y = r["dense"](t)
        from aipatent_trans import _index
        w = _index(y[0], y[1], y[2], y[3], r["P"])[0]; rel = (w - r["old"]["W"]) / r["gap"]
        print(f"{tag}, phi={phi}: consumption first at or above the old path at year {t[np.argmax(rel >= 0)]:.2f}; minimum {rel.min():+.2f} of the gap")
