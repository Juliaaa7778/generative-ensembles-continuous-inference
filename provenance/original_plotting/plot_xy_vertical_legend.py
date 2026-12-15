from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DATA = Path("data/xy/xy.txt")
TI_DATA = Path("work/figure_review/xy_ti_reference.txt")
AMIS_DATA = Path("work/figure_review/xy_amis_continuous.txt")
BOOT_DATA = Path("work/figure_review/xy_relative_error_ci.txt")
OUT = Path("outputs/figures/XY_vertical_legend_v6")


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

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.65,
        "lines.linewidth": 1.25,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    green = "#2CA02C"
    reference = "#666666"
    fig, ax = plt.subplots(figsize=(3.45, 2.65))
    ax.fill_between(beta, f_boot_lo, f_boot_hi,
                    color=green, alpha=0.16, lw=0, label="95% bootstrap CI")
    ax.plot(beta, f_ti, color=reference, lw=1.55, ls="-", label="TI reference", zorder=2)
    ax.plot(beta, f_amis, color=green, lw=1.15, ls="--",
            label="MH-AMIS", zorder=3)
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"$f(\beta)$")
    ax.set_xlim(0.4, 2.0)
    ax.set_ylim(-4.98, -1.95)
    legend = ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.96, 0.61),
                       ncol=1, handlelength=2.3, borderpad=0.2, labelspacing=0.45,
                       borderaxespad=0)
    ax.text(-0.16, 1.04, "a", transform=ax.transAxes, fontsize=9, fontweight="bold")

    inset = ax.inset_axes([0.49, 0.16, 0.47, 0.40])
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

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    main()
