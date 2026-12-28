from style import apply_style, layout, inset as make_inset, finish
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/xy/xy.txt'
TI_DATA=ROOT/'data/xy/xy_ti_reference.txt'
AMIS_DATA=ROOT/'data/xy/xy_amis_continuous.txt'
BOOT_DATA=ROOT/'data/xy/xy_relative_error_ci.txt'

def main():
    data = np.loadtxt(DATA, skiprows=1)
    beta, _, f_ti, rel_err = data[:, 0], data[:, 1], data[:, 2], data[:, 3]
    amis = np.loadtxt(AMIS_DATA, skiprows=1)
    bootstrap = np.loadtxt(BOOT_DATA)
    assert np.allclose(bootstrap[:, 0], beta, rtol=0, atol=5e-11)
    assert np.array_equal(bootstrap[:, 1], rel_err)
    f_amis, f_boot_lo, f_boot_hi = amis[:, 1], amis[:, 9], amis[:, 10]
    ti = np.loadtxt(TI_DATA, comments="#")
    ti_beta, ti_f, ti_err = ti[:, 0], ti[:, 4], ti[:, 6]
    ti_err = np.nan_to_num(ti_err, nan=0.0)

    apply_style()

    green = "#2CA02C"
    reference = "#666666"
    fig, axes = layout('D'); ax=axes[0]
    ax.fill_between(beta, f_boot_lo, f_boot_hi,
                    color=green, alpha=0.16, lw=0, label="95% bootstrap CI")
    ax.plot(beta, f_ti, color=reference, lw=1.55, ls="-", label="TI reference", zorder=2)
    ax.plot(beta, f_amis, color=green, lw=1.15, ls="--",
            label="Uni-MIS", zorder=3)
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"$f(\beta)$")
    ax.set_xlim(0.4, 2.0)
    ax.set_xticks([.5,1.,1.5,2.])
    ax.set_ylim(-4.98, -1.95)
    legend = ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.98, 0.56),
                       ncol=1, handlelength=2.3, borderpad=0.2, labelspacing=0.45,
                       borderaxespad=0)

    inset = make_inset(ax,[0.52, 0.10, 0.44, 0.36])
    rel_boot_lo, rel_boot_hi = bootstrap[:, 2], bootstrap[:, 4]
    inset.fill_between(beta, rel_boot_lo, rel_boot_hi,
                       color=green, alpha=0.18, lw=0)
    inset.semilogy(beta, rel_err, color=green, lw=1.0)
    inset.set_xlabel("")
    inset.set_ylabel("Rel. Err.", fontsize=7)
    inset.set_xlim(0.4, 2.0)
    inset.tick_params(axis="both", labelsize=6, pad=1.5, width=0.5)
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.55)
    lower = min(1e-7, 10.0 ** np.floor(np.log10(min(rel_boot_lo.min(), rel_err.min()))))
    upper = max(3e-5, 1.1 * rel_boot_hi.max())
    inset.set_ylim(lower, upper)
    inset.set_yticks(10.0 ** np.arange(np.log10(lower), np.floor(np.log10(upper)) + 1))

    fig.canvas.draw()
    box = legend.get_window_extent(fig.canvas.get_renderer())
    gap = box.y0 - inset.get_window_extent().y1
    assert box.x0 >= ax.bbox.x0 and box.x1 <= ax.bbox.x1
    assert gap > 0
    for line in ax.lines:
        points = ax.transData.transform(line.get_xydata())
        assert not np.any((points[:,0] >= box.x0) & (points[:,0] <= box.x1)
                          & (points[:,1] >= box.y0) & (points[:,1] <= box.y1))
    print(f'Legend within main axes, no curve overlap, inset gap {gap/fig.dpi*72:.2f} pt')

    finish(fig,'xy_continuous')


if __name__ == "__main__":
    main()
