from pathlib import Path as _PortablePath  # repository-relative execution
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

# ==========================================
# PRL 样式 — 字体放大版
# ==========================================
plt.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset":   "stix",
    "font.size":          11,       # 基础字体放大
    "axes.labelsize":     12,       # 轴标签放大
    "xtick.labelsize":    10,       # 刻度放大
    "ytick.labelsize":    10,       # 刻度放大
    "legend.fontsize":    10,       # 图例放大
    "xtick.direction":    "in",
    "ytick.direction":    "in",
    "xtick.top":          False,    
    "ytick.right":        False,    # 默认关闭右侧，双轴时会单独开启
    "xtick.major.size":   4,
    "xtick.minor.size":   2.5,
    "ytick.major.size":   4,
    "ytick.minor.size":   2.5,
    "xtick.major.width":  0.8,
    "ytick.major.width":  0.8,
    "axes.linewidth":     0.8,
    "axes.edgecolor":     "black",
    "lines.linewidth":    1.5,      # 线条微调加粗
})

def load_eval_data(path):
    """
    读取训练点观测量文件 (VAN)
    对应: L64_OBC_multitemp_seed11_observables.txt
    列格式: beta E_per_spin std_E M_per_spin ...
    """
    try:
        data = np.loadtxt(path, comments="#")
        if data.ndim == 1:
            return data[0:1], data[1:2], data[3:4]
        return data[:, 0], data[:, 1], data[:, 3]
    except Exception as e:
        print(f"Error loading eval data {path}: {e}")
        return None, None, None

def load_amis_data(path):
    """
    读取重新估计的连续观测量文件 (AMIS)
    对应: estimate_observables_fixed.txt
    跳过前两行 (表头和虚线横线)，列格式: beta E/n |m|
    """
    try:
        data = np.loadtxt(path, skiprows=2)
        if data.ndim == 1:
            return data[0:1], data[1:2], data[2:3]
        return data[:, 0], data[:, 1], data[:, 2]
    except Exception as e:
        print(f"Error loading AMIS data {path}: {e}")
        return None, None, None

def main():
    # --- 1. 配置文件路径 ---
    work_dir  = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L64_observables_2')
    eval_path = os.path.join(work_dir, "L64_OBC_multitemp_seed11_observables.txt")
    amis_path = os.path.join(work_dir, "estimate_observables_fixed.txt")
    out_dir   = work_dir # 你也可以将其设为其他输出目录
    
    # --- 2. 加载数据 ---
    eval_b, eval_e, eval_m = load_eval_data(eval_path)
    amis_b, amis_e, amis_m = load_amis_data(amis_path)

    if amis_b is None:
        print("AMIS data is missing. Please check the file path.")
        return

    # ==========================================
    # --- 3. 绘图部分 - PRL 单栏尺寸 ---
    # ==========================================
    fig, ax1 = plt.subplots(figsize=(3.375, 2.5)) 

    c_eng = "#e41a1c"   # 稍微深一点的红色，PRL打印友好
    c_mag = "#377eb8"   # 稍微深一点的蓝色

    # --- 左侧 Y 轴 (Energy) ---
    ax1.set_xlabel(r"$\beta$", labelpad=3)
    ax1.set_ylabel(r"$\langle E \rangle / N$", color=c_eng, labelpad=4)
    ax1.tick_params(axis="y", labelcolor=c_eng, right=False)
    ax1.spines["left"].set_color(c_eng)     
    ax1.spines["left"].set_linewidth(1.0)

    # 画训练点 (VAN)
    if eval_b is not None:
        ax1.plot(eval_b, eval_e, color=c_eng, alpha=0.6, linestyle="none",
                 marker="o", markersize=3.0, markerfacecolor="none") 
    # 画估计曲线 (AMIS)
    ax1.plot(amis_b, amis_e, color=c_eng, linestyle="-", linewidth=1.5)

    # --- 右侧 Y 轴 (Magnetization) ---
    ax2 = ax1.twinx()
    ax2.set_ylabel(r"$|m|$", color=c_mag, labelpad=4)
    ax2.tick_params(axis="y", labelcolor=c_mag, direction="in", right=True)
    ax2.spines["right"].set_color(c_mag)   
    ax2.spines["right"].set_linewidth(1.0)

    # 画训练点 (VAN)
    if eval_b is not None:
        ax2.plot(eval_b, eval_m, color=c_mag, alpha=0.6, linestyle="none",
                 marker="o", markersize=3.0, markerfacecolor="none")
    # 画估计曲线 (AMIS)
    ax2.plot(amis_b, amis_m, color=c_mag, linestyle="-", linewidth=1.5)

    # 上下边框设为黑色
    ax1.spines["top"].set_color("black")
    ax1.spines["bottom"].set_color("black")
    ax2.spines["top"].set_color("black")
    ax2.spines["bottom"].set_color("black")

    # --- 自定义合并图例 ---
    eval_handle = mlines.Line2D([], [], color="gray", linestyle="none",
                                marker="o", markersize=3.0, markerfacecolor="none",
                                label="VAN")
    amis_handle = mlines.Line2D([], [], color="gray", linestyle="-", linewidth=1.5,
                                label="AMIS")

    ax1.legend(handles=[eval_handle, amis_handle], 
               loc="center right", 
               frameon=False, 
               handlelength=1.5,
               borderaxespad=0.4,
               fontsize=8)

    plt.tight_layout(pad=0.3)
    
    # --- 4. 保存图片 ---
    # 为了防止覆盖原来的图，我在文件名里加了 _replot 后缀
    pdf_path = os.path.join(out_dir, "observables_prl_replot.pdf")
    png_path = os.path.join(out_dir, "observables_prl_replot.png")
    fig.savefig(pdf_path, format="pdf", dpi=300, bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Figures saved to:\n{pdf_path}\n{png_path}")

if __name__ == "__main__":
    main()