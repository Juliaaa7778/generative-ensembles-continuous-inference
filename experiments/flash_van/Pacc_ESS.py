from pathlib import Path as _PortablePath  # repository-relative execution
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

plt.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset":   "stix",
    "font.size":          10,
    "axes.labelsize":     11,
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "legend.fontsize":    8,
    "xtick.direction":    "in",
    "ytick.direction":    "in",
    "xtick.top":          False,
    "ytick.right":        False,
    "xtick.major.size":   4,
    "xtick.minor.size":   2.5,
    "ytick.major.size":   4,
    "ytick.minor.size":   2.5,
    "xtick.major.width":  0.8,
    "ytick.major.width":  0.8,
    "axes.linewidth":     0.8,
    "axes.edgecolor":     "black",
    "lines.linewidth":    1.2,
    "lines.markersize":   4.5,
})

def read_results(file_path):
    betas, p_accs, norm_esses = [], [], []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('beta') or line.startswith('-'):
                continue
            parts = line.split()
            if len(parts) >= 5:
                betas.append(float(parts[0]))
                p_accs.append(float(parts[2]))
                norm_esses.append(float(parts[4]))
    return np.array(betas), np.array(p_accs), np.array(norm_esses)

def main():
    target_file = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L64_observables_2/combined_results.txt')
    train_file  = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L64_observables_2/combined_results_training.txt')
    out_dir     = os.path.dirname(target_file)

    # 读取 target 数据
    betas, p_accs, norm_esses = read_results(target_file)
    if len(betas) > 1:
        betas = betas[1:]
        p_accs = p_accs[1:]
        norm_esses = norm_esses[1:]

    # 读取训练点数据
    train_betas, train_p_accs, train_norm_esses = read_results(train_file)
    if len(train_betas) > 1:
        train_betas = train_betas[1:]
        train_p_accs = train_p_accs[1:]
        train_norm_esses = train_norm_esses[1:]
    print(f"Loaded {len(train_betas)} training point results from {train_file}")

    # 画图
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.375, 3.15), sharex=True,
                                    gridspec_kw={'hspace': 0.0})
    line_color = '#1f77b4'
    train_color = '#d62728'

    for ax in [ax1, ax2]:
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
            spine.set_color("black")

    # 子图 1: P_acc
    ax1.plot(betas, p_accs, color=line_color, lw=1.5, alpha=0.9, zorder=3)
    ax1.scatter(train_betas, train_p_accs, color=train_color, s=4, zorder=4)
    ax1.set_ylabel(r"$P_{\!\!\mathrm{acc}}$", labelpad=2)
    ax1.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune='lower'))
    ax1.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))
    ax1.text(0.03, 0.06, '(a)', transform=ax1.transAxes, fontsize=11,
             verticalalignment='bottom', horizontalalignment='left')
    ax1.tick_params(labelbottom=False, bottom=False)

    # 子图 2: Normalized ESS
    ax2.plot(betas, norm_esses, color=line_color, lw=1.5, alpha=0.9,
             label='AMIS', zorder=3)
    ax2.scatter(train_betas, train_norm_esses, color=train_color,
                s=4, zorder=4, label='VAN')
    ax2.set_ylabel(r"Normalized ESS", labelpad=2)
    ax2.set_xlabel(r"$\beta$", labelpad=2)
    ax2.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune='lower'))
    ax2.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))
    ax2.xaxis.set_minor_locator(ticker.AutoMinorLocator(2))
    ax2.legend(frameon=False, loc='lower right', fontsize=8, borderpad=0,
               labelspacing=0.2, handlelength=1.0, handletextpad=0.4)
    ax2.text(0.03, 0.06, '(b)', transform=ax2.transAxes, fontsize=11,
             verticalalignment='bottom', horizontalalignment='left')

    x_min, x_max = betas.min(), betas.max()
    ax2.set_xlim(x_min - 0.01, x_max + 0.01)

    plt.tight_layout(pad=0.2)

    fig_pdf = os.path.join(out_dir, "efficiency_metrics.pdf")
    fig_png = os.path.join(out_dir, "efficiency_metrics.png")
    fig.savefig(fig_pdf, format="pdf", dpi=300, bbox_inches="tight")
    fig.savefig(fig_png, format="png", dpi=300, bbox_inches="tight")
    print(f"Plot saved to {fig_pdf} and {fig_png}")
    plt.close(fig)

if __name__ == "__main__":
    main()