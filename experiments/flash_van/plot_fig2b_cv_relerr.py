
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 10,
    "axes.titlesize": 10, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "lines.linewidth": 1.2, "lines.markersize": 3,
    "figure.dpi": 300, "xtick.direction": "in", "ytick.direction": "in",
    "axes.linewidth": 0.8,
})
HOME = os.path.expanduser("~")

def darken(color, f=0.55):
    r, g, b = to_rgb(color); return (r*f, g*f, b*f)
def load_two_col(path):
    d = np.loadtxt(path, skiprows=2); return d[:,0], d[:,1]
def load_kacward(path):
    bs, cs = [], []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("#"): continue
            p = ln.split()
            if len(p) < 5: continue
            try: bs.append(float(p[0])); cs.append(float(p[4]))
            except ValueError: continue
    return np.array(bs), np.array(cs)

cv_configs = [
    {"L":16,"color":"#1f77b4",
     "amis":f"{HOME}/flash_van/out/L16_observables_2/specific_heat_data.txt",
     "kw":f"{HOME}/kacward_sampling-master/output/kacward_L16_0.0001.txt",
     "train":f"{HOME}/flash_van/out/L16_observables_2/training_points_cv.txt"},
    {"L":32,"color":"#2ca02c",
     "amis":f"{HOME}/flash_van/out/L32_observables/specific_heat_data.txt",
     "kw":f"{HOME}/kacward_sampling-master/output/kacward_L32_0.0001.txt",
     "train":f"{HOME}/flash_van/out/L32_observables/training_points_cv.txt"},
    {"L":64,"color":"#d62728",
     "amis":f"{HOME}/flash_van/out/L64_observables_2/specific_heat_data.txt",
     "kw":f"{HOME}/kacward_sampling-master/output/kacward_L64_0.0001.txt",
     "train":f"{HOME}/flash_van/out/L64_observables_2/training_points_cv.txt"},
]

fig, (axB, axE) = plt.subplots(1, 2, figsize=(5.5, 2.4))
err_table = []
for cfg in cv_configs:
    ab, ac = load_two_col(cfg["amis"])
    axB.plot(ab, ac, color=cfg["color"], ls="-", lw=1.2, alpha=0.55, zorder=3)
    kb, kc = load_kacward(cfg["kw"])
    axB.plot(kb, kc, color=cfg["color"], ls="--", lw=1.2, alpha=0.9, zorder=4)
    tb, tc = load_two_col(cfg["train"])
    axB.scatter(tb, tc, s=5, color=darken(cfg["color"]), zorder=5, linewidths=0)
    kc_on = np.interp(ab, kb, kc)
    rel = np.abs((ac - kc_on) / np.clip(np.abs(kc_on), 1e-12, None))
    axE.semilogy(ab, rel, color=cfg["color"], lw=1.1, label=fr"$L={cfg['L']}$")
    err_table.append((cfg["L"], ab, rel))

axB.set_xlabel(r"$\beta$", labelpad=2)
axB.set_ylabel(r"$C_v/N$", labelpad=3)
axB.set_xlim(0.08, 1.02); axB.set_ylim(bottom=0)
axB.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
axB.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
legend_b = [
    Line2D([], [], color="#1f77b4", ls="-", lw=1.2, label="$L=16$"),
    Line2D([], [], color="#2ca02c", ls="-", lw=1.2, label="$L=32$"),
    Line2D([], [], color="#d62728", ls="-", lw=1.2, label="$L=64$"),
    Line2D([], [], color="gray", ls="-",  lw=1.2, alpha=0.55, label="MH-AMIS"),
    Line2D([], [], color="gray", ls="--", lw=1.2, alpha=0.9,  label="Exact"),
    Line2D([], [], color="gray", marker="o", ls="None", ms=2.8, label="Train"),
]
axB.legend(handles=legend_b, frameon=False, loc="upper right", ncol=1,
           handlelength=1.3, borderpad=0.3, labelspacing=0.22, handletextpad=0.4)
axB.text(0.04, 0.96, "(a)", transform=axB.transAxes, fontsize=10,
         va="top", ha="left", fontweight="bold")

axE.axvline(0.4407, color="0.5", ls=":", lw=0.9)
axE.set_xlabel(r"$\beta$", labelpad=2)
axE.set_ylabel(r"Rel. error in $C_v/N$", labelpad=3)
axE.set_xlim(0.08, 1.02)
axE.legend(frameon=False, loc="lower right", handlelength=1.3, labelspacing=0.25)
axE.text(0.04, 0.96, "(b)", transform=axE.transAxes, fontsize=10,
         va="top", ha="left", fontweight="bold")

plt.tight_layout(pad=0.4, w_pad=1.4)
plt.savefig(f"{HOME}/flash_van/fig2b_cv_relerr.pdf", bbox_inches="tight")
plt.savefig(f"{HOME}/flash_van/fig2b_cv_relerr.png", dpi=300, bbox_inches="tight")
plt.close()

out_dir = f"{HOME}/flash_van/out/cv_relerr"
os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, "cv_relerr_summary.txt"), "w") as f:
    f.write(f"{'L':>4} {'median':>12} {'mean':>12} {'max':>12} {'beta@max':>10}\n")
    for L, ab, rel in err_table:
        f.write(f"{L:>4d} {np.median(rel):>12.4e} {rel.mean():>12.4e} {rel.max():>12.4e} {ab[rel.argmax()]:>10.4f}\n")
print("saved fig2b_cv_relerr.{pdf,png} and", out_dir)
for L, ab, rel in err_table:
    print(f"  L={L}: median={np.median(rel):.2e} mean={rel.mean():.2e} max={rel.max():.2e}@beta={ab[rel.argmax()]:.3f}")
