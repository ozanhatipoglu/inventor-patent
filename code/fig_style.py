import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

WIDTH = 6.27

def apply():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False, "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "legend.title_fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.direction": "out", "ytick.direction": "out", "axes.grid": True, "grid.color": "0.9", "grid.linewidth": 0.5,
        "axes.axisbelow": True, "legend.frameon": False, "axes.titlelocation": "left", "axes.titlepad": 4,
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
