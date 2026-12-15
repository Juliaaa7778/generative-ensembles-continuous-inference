"""
plot_specific_heat_multi_L.py
==============================
多 L 比较图：
  - AMIS 实线
  - Kac-Ward 精确解虚线
  - 训练点黑色圆点（读取 training_points_cv.txt，由 kacward_specific_heat_v2.py 生成）

用法:
    python plot_specific_heat_multi_L.py
（路径在下方 configs 里直接修改）
"""
from pathlib import Path as _PortablePath  # repository-relative execution
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

def darken_color(color, factor=0.5):
    r, g, b = to_rgb(color)
    return (r * factor, g * factor, b * factor)

# ──────────────────────────────────────────────
# PRL 样式
# ──────────────────────────────────────────────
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
    "xtick.top":          True,
    "ytick.right":        True,
    "xtick.major.size":   4,
    "xtick.minor.size":   2.5,
    "ytick.major.size":   4,
    "ytick.minor.size":   2.5,
    "axes.linewidth":     0.8,
    "lines.linewidth":    1.2,
})


# ──────────────────────────────────────────────
# 读取函数
# ──────────────────────────────────────────────

def load_kacward_txt(path):
    """读取 Kac-Ward 文件（第1列 beta，第5列 Cv）。"""
    betas, cvs = [], []
    try:
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                betas.append(float(parts[0]))
                cvs.append(float(parts[4]))
    except Exception as e:
        print(f"  [WARN] KW file not loaded: {e}")
        return None, None
    return (np.array(betas), np.array(cvs)) if betas else (None, None)


def load_two_column_txt(path):
    """
    读取两列的 .txt 文件（首两行为 header + 分割线，之后为数据）。
    格式与 specific_heat_data.txt / training_points_cv.txt 相同。
    """
    try:
        data = np.loadtxt(path, skiprows=2)
        if data.ndim == 1:
            return data[0:1], data[1:2]
        return data[:, 0], data[:, 1]
    except Exception as e:
        print(f"  [WARN] File not loaded ({path}): {e}")
        return None, None


# ──────────────────────────────────────────────
# main
# ──────────────────────────────────────────────

def main():
    # ============================================================
    # 配置：每个 L 的数据路径
    # amis_path          → specific_heat_data.txt   (稠密网格实线)
    # kw_path            → kacward_L*.txt            (精确解虚线)
    # train_cv_path      → training_points_cv.txt   (黑点; 由 v2 脚本生成)
    # ============================================================
    configs = [
        {
            "L":            16,
            "amis_path":    str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L16_observables_2/specific_heat_data.txt'),
            "kw_path":      str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'kacward_legacy/output/kacward_L16_0.0001.txt'),
            "train_cv_path":str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L16_observables_2/training_points_cv.txt'),
            "color":        "#1f77b4",   # 蓝
            "dark_dot": darken_color("#1f77b4", 0.55),
        },
        {
            "L":            32,
            "amis_path":    str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L32_observables/specific_heat_data.txt'),
            "kw_path":      str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'kacward_legacy/output/kacward_L32_0.0001.txt'),
            "train_cv_path":str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L32_observables/training_points_cv.txt'),
            "color":        "#2ca02c",   # 绿
            "dark_dot": darken_color("#2ca02c", 0.55),
        },
        {
            "L":            64,
            "amis_path":    str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L64_observables_2/specific_heat_data.txt'),
            "kw_path":      str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'kacward_legacy/output/kacward_L64_0.0001.txt'),
            "train_cv_path":str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L64_observables_2/training_points_cv.txt'),
            "color":        "#d62728",   # 红
            "dark_dot": darken_color("#d62728", 0.55),
        },
    ]

    fig, ax = plt.subplots(figsize=(3.375, 2.9))

    # 训练点图例只添加一次
    training_dot_label_added = False

    for cfg in configs:
        color = cfg['color']
        L_str = f"$L={cfg['L']}$"

        # ── 1. AMIS 实线 ─────────────────────────────────────────────
        amis_b, amis_c = load_two_column_txt(cfg['amis_path'])
        if amis_b is not None:
            ax.plot(amis_b, amis_c,
                    color=color, linestyle='-', lw=1.2, alpha=0.5, zorder=3,
                    )

        # ── 2. Kac-Ward 虚线（精确解）────────────────────────────────
        kw_b, kw_c = load_kacward_txt(cfg['kw_path'])
        if kw_b is not None:
            ax.plot(kw_b, kw_c,
                    color=color, linestyle='--', lw=1.2, alpha=0.9, zorder=4)

        # ── 3. 训练点黑色圆点 ─────────────────────────────────────────
        tr_b, tr_c = load_two_column_txt(cfg['train_cv_path'])
        if tr_b is not None:
            if not training_dot_label_added:
                ax.scatter(tr_b, tr_c,
                           s=6, color=cfg['dark_dot'], zorder=5, linewidths=0,
                           )

    # ── 坐标轴 & 图例 ─────────────────────────────────────────────────
    ax.set_xlabel(r"$\beta$", labelpad=3)
    ax.set_ylabel(r"$C_v / N$", labelpad=4)
    ax.set_xlim(0.08, 1.02)
    ax.set_ylim(bottom=0)

    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))

    legend_handles = [
        # 颜色 → L
        Line2D([], [], color='#1f77b4', ls='-', lw=1.2, label='$L=16$'),
        Line2D([], [], color='#2ca02c', ls='-', lw=1.2, label='$L=32$'),
        Line2D([], [], color='#d62728', ls='-', lw=1.2, label='$L=64$'),
        # 线型 → 方法（用灰/黑色统一颜色）
        Line2D([], [], color='gray', ls='-',  lw=1.2, alpha=0.5, label='AMIS'),
        Line2D([], [], color='gray', ls='--', lw=1.2, alpha=0.9, label='Exact'),
        Line2D([], [], color='gray', marker='o', ls='None', ms=3, label='VAN'),
    ]

    ax.legend(handles=legend_handles, frameon=False, loc='upper right',
            ncol=2, handlelength=1.5, borderpad=0.4, labelspacing=0.3,
            columnspacing=1.0)

    plt.tight_layout(pad=0.3)

    out_name = "specific_heat_multi_L_with_training"
    plt.savefig(f"{out_name}.pdf", format="pdf", dpi=300, bbox_inches="tight")
    plt.savefig(f"{out_name}.png", format="png", dpi=300, bbox_inches="tight")
    print(f"Figure saved as {out_name}.pdf / .png")


if __name__ == "__main__":
    main()