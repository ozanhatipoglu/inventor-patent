import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import fig_style

fig_style.apply()

D = json.load(open("reach_data.json"))
A = D["panel_a"]
C_INV, C_EXC = cm.viridis(0.05), cm.viridis(0.62)
C_M1, C_M4, C_BL = cm.viridis(0.05), cm.viridis(0.45), cm.viridis(0.80)

fig = plt.figure(figsize=(fig_style.WIDTH, 6.4))
gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0], hspace=0.55, wspace=0.30, bottom=0.14, top=0.95)
ax = fig.add_subplot(gs[0, :])

x = np.linspace(0, 2.1, 421)
sig = A["theta15"]["sigma"]
ax.plot(x, x, color=C_INV, lw=0.7, ls=(0, (2, 2)))
ax.plot(x, 2 * x, color=C_EXC, lw=0.7, ls=(0, (2, 2)))
ax.axhline(sig, color="0.25", lw=0.9)
ax.text(2.08, sig - 0.06, r"best step without AI, $\sigma$", fontsize=7.5, color="0.15", ha="right", va="top")
inv, exc = np.maximum(sig, x), np.maximum(sig, 2 * x)
ax.fill_between(x, inv, exc, where=exc > inv, color=C_EXC, alpha=0.18, lw=0)
ax.plot(x, inv, color=C_INV, lw=1.7)
ax.plot(x, exc, color=C_EXC, lw=1.7)
ax.plot([sig / 2], [sig], "o", ms=4, color="0.15", zorder=5)
ax.annotate(r"threshold $\varphi=\sigma/2$", xy=(sig / 2, sig), xytext=(0.04, 1.75), fontsize=7.5,
            arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3"))
ax.text(1.62, 3.55, "exclusion:\n" + r"total step $>2\varphi$", fontsize=7.5, color=C_EXC, ha="right", va="center")
ax.text(1.93, 1.55, "inventorship rule:\n" + r"total step $\geq\varphi$", fontsize=7.5, color=C_INV, ha="left", va="center")
phis, alph = np.array(A["theta15"]["phi"]), np.array(A["theta15"]["alpha"])
for p in (1.0, 2.0):
    a = np.interp(p, phis, alph)
    ax.text(p, (max(sig, p) + max(sig, 2 * p)) / 2, rf"$\alpha^*={a:.2f}$", fontsize=7, ha="center", va="center",
            color="0.15", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
a5 = np.interp(0.5, phis, alph)
ax.annotate(rf"$\alpha^*={a5:.2f}$", xy=(0.5, 0.8), xytext=(0.62, 1.75), fontsize=7, color="0.15",
            arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3"))
ax.set_xlim(0, 2.1); ax.set_ylim(0, 4.3)
ax.set_xlabel(r"AI reach $\varphi=\theta\ln(1+s_M)$, typical improvements")
ax.set_ylabel(r"total step $\theta\ln(1+S)$")
ax.set_title("(a) The total step the office chooses: exclusion counts the reach twice")

axes = [fig.add_subplot(gs[1, j]) for j in range(3)]
YMAX = {"0.5": 0.06, "1.0": 0.4, "2.0": 0.8}
YTICKS = {"0.5": [0, 0.02, 0.04, 0.06], "1.0": [0, 0.1, 0.2, 0.3, 0.4], "2.0": [0, 0.2, 0.4, 0.6, 0.8]}
for j, (axb, p) in enumerate(zip(axes, ("0.5", "1.0", "2.0"))):
    B = D["panel_b"][p]; om = np.array(B["omega"])
    m1, m4, bl = (np.array(B[k]) for k in ("disp_m1", "disp_m4", "block_xi0.5"))
    axb.fill_between(om, 0, m1, color=C_M1, alpha=0.10, lw=0)
    axb.plot(om, m1, color=C_M1, lw=1.6, label="displacement, one holder")
    axb.plot(om, m4, color=C_M4, lw=1.6, ls=(0, (5, 2)), label="displacement, four holders")
    axb.plot(om, bl, color=C_BL, lw=1.8, ls=(0, (1, 1.2)), label=r"blocking, improver's share $\xi=\frac{1}{2}$")
    axb.set_xlim(0, 1); axb.set_ylim(0, YMAX[p]); axb.set_yticks(YTICKS[p])
    axb.set_yticklabels([f"{v:g}" for v in YTICKS[p]])
    axb.set_xticks([0, 0.5, 1]); axb.set_xticklabels(["0", "0.5", "1"])
    axb.set_title(rf"reach $\varphi={float(p):g}$", fontsize=8.5)
    axb.set_xlabel(r"false-grant rate $\omega$")
    if j == 0:
        axb.set_ylabel(r"tolerable false-denial rate $\alpha^*$")
ax0 = axes[0]
ax0.set_title("reach $\\varphi=0.5$\n(vertical scale $\\times 13$)", fontsize=8.5)
ax0.annotate(r"$\alpha^*=0.05$ at $\omega=0$", xy=(0.0, 0.052), xytext=(0.30, 0.047), fontsize=7, color="0.15",
             arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3"))
for w in (0.07, 0.18, 0.38):
    ax0.plot([w], [0], "|", ms=6, color="0.2", clip_on=False, zorder=6)
ax0.text(0.44, 0.024, "zero from $\\omega=$\n0.07, four holders\n0.18, one holder\n0.38, blocking",
         fontsize=7, color="0.25", ha="left", va="center")
axes[0].text(0.0, 1.20, "(b) How often the office can err and still beat the size rule", transform=axes[0].transAxes,
             fontsize=9, ha="left", va="bottom")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, handlelength=2.6, columnspacing=1.6,
           bbox_to_anchor=(0.5, 0.0), frameon=False)

fig.savefig("reach_figure.pdf"); fig.savefig("reach_figure.png", dpi=200)
