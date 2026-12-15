import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.lines as mlines
import torch
from scipy.special import logsumexp

from build_sample_pool_ddp import SamplePoolBuilder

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


def load_observables_txt(path):
    """读取 _observables.txt，返回 (beta, energy, magnetization)
    文件格式：# beta E_per_spin std_E M_per_spin std_M Cv_per_spin
    取第0列(beta)、第1列(E_per_spin)、第3列(M_per_spin)
    """
    try:
        data = np.loadtxt(path, comments="#")
        if data.ndim == 1:
            return data[0:1], data[1:2], data[3:4]
        return data[:, 0], data[:, 1], data[:, 3]
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None, None, None

def compute_mcmc_alpha(pool, target_beta, n_mcmc_steps=92000):
    energies         = pool['energies']
    log_probs_matrix = pool['log_probs_matrix']
    K                = log_probs_matrix.shape[1]
    N_pool           = len(energies)
    samples_per_beta = N_pool // K

    log_q_mix = logsumexp(log_probs_matrix - np.log(K), axis=1)
    log_w     = -target_beta * energies - log_q_mix

    current_idx = np.random.randint(N_pool)
    accepted_indices = []

    log_rand = np.log(np.random.rand(n_mcmc_steps))
    proposals = np.random.randint(0, N_pool, size=n_mcmc_steps)

    for i in range(n_mcmc_steps):
        prop = proposals[i]
        log_ratio = log_w[prop] - log_w[current_idx]
        if log_ratio >= 0 or log_rand[i] < log_ratio:
            current_idx = prop
        accepted_indices.append(current_idx)

    accepted_indices = np.array(accepted_indices, dtype=np.int32)
    N_total = len(accepted_indices)

    k_of_sample = accepted_indices // samples_per_beta
    k_of_sample = np.clip(k_of_sample, 0, K - 1)

    N_acc_k = np.bincount(k_of_sample, minlength=K)
    alpha    = N_acc_k / N_total

    return alpha, N_total, N_acc_k

def build_reweighted_pool(pool, alpha, N_acc_k):
    energies         = pool['energies']
    configs          = pool['configs']
    log_probs_matrix = pool['log_probs_matrix']
    K                = log_probs_matrix.shape[1]
    N_pool           = len(energies)
    samples_per_beta = N_pool // K

    new_energies, new_configs, new_log_probs = [], [], []

    for k in range(K):
        n_draw = N_acc_k[k]
        if n_draw == 0: continue
        start = k * samples_per_beta
        replace = n_draw > samples_per_beta
        chosen = np.random.choice(samples_per_beta, size=n_draw, replace=replace)
        idx = start + chosen

        new_energies.append(energies[idx])
        new_configs.append(configs[idx])
        new_log_probs.append(log_probs_matrix[idx])

    return {
        'energies':         np.concatenate(new_energies, axis=0),
        'configs':          np.concatenate(new_configs, axis=0),
        'log_probs_matrix': np.concatenate(new_log_probs, axis=0),
        'alpha':            alpha,
    }

def estimate_observables(pool, target_beta, alpha=None):
    energies         = pool['energies']
    configs          = pool['configs']
    log_probs_matrix = pool['log_probs_matrix']
    K                = log_probs_matrix.shape[1]
    N                = configs.shape[1] ** 2

    if alpha is None:
        alpha = np.ones(K) / K

    log_alpha = np.log(np.clip(alpha, 1e-300, None))
    log_q_mix = logsumexp(log_probs_matrix + log_alpha[np.newaxis, :], axis=1)

    log_w     = -target_beta * energies - log_q_mix
    w_shifted = np.exp(log_w - np.max(log_w))
    w_norm    = w_shifted / np.sum(w_shifted)

    spins = 2 * configs - 1
    m_abs = np.abs(np.mean(spins, axis=(1, 2)))

    return {
        'beta':          target_beta,
        'energy':        np.sum(w_norm * energies) / N,
        'magnetization': np.sum(w_norm * m_abs),
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pool_path",        type=str,   default=None)
    p.add_argument("--model_path",       type=str,   default=None)
    p.add_argument("--device",           type=str,   default="cuda:1")
    p.add_argument("--seed",             type=int,   default=7)
    p.add_argument("--samples_per_beta", type=int,   default=10000)
    p.add_argument("--batch_size",       type=int,   default=1000)
    p.add_argument("--boundary",         type=str,   default="OBC", choices=["OBC", "PBC"])
    p.add_argument("--z2",               action="store_true")
    p.add_argument("--n_mcmc_steps",     type=int,   default=None)
    p.add_argument("--beta_min",         type=float, default=None)
    p.add_argument("--beta_max",         type=float, default=None)
    p.add_argument("--out_dir",          type=str,   default=None)
    
    p.add_argument("--L",                type=int,   default=64)
    p.add_argument("--patch_size",       type=int,   default=2)
    p.add_argument("--token_dim",        type=int,   default=128)
    p.add_argument("--pos_dim",          type=int,   default=128)
    p.add_argument("--n_layers",         type=int,   default=4)
    p.add_argument("--n_heads",          type=int,   default=4)

    p.add_argument("--eval_path",        type=str,   default=None,
                   help="Path to _observables.txt (columns: beta E_per_spin std_E M_per_spin ...)")

    args = p.parse_args()
    torch.manual_seed(args.seed)

    # ---- 1. 加载或构建 Pool ----
    if args.pool_path is not None:
        pool    = SamplePoolBuilder.load_sample_pool(args.pool_path)
        out_dir = args.out_dir or os.path.dirname(args.pool_path) or "."
    elif args.model_path is not None:
        builder = SamplePoolBuilder(
            model_path=args.model_path, device=args.device, boundary=args.boundary, z2=args.z2,
            L=args.L, patch_size=args.patch_size, token_dim=args.token_dim, pos_dim=args.pos_dim,
            n_layers=args.n_layers, n_heads=args.n_heads,
        )
        pool = builder.build_sample_pool(samples_per_beta=args.samples_per_beta, batch_size=args.batch_size)
        out_dir = args.out_dir or os.path.dirname(args.model_path) or "."
    else:
        raise SystemExit("Must specify either --pool_path or --model_path")

    os.makedirs(out_dir, exist_ok=True)

    if args.n_mcmc_steps is None or args.n_mcmc_steps <= 0:
        K = len(pool['betas'])
        n_mcmc_steps = K * (len(pool['energies']) // K)
    else:
        n_mcmc_steps = args.n_mcmc_steps

    # ---- 2. Target Betas ----
    b_min = args.beta_min if args.beta_min is not None else pool['betas'].min()
    b_max = args.beta_max if args.beta_max is not None else pool['betas'].max()
    
    target_betas = np.linspace(b_min, b_max, 200)
    # ---- 3. 计算结果 ----
    results = []
    for tb in target_betas:
        alpha, N_total, N_acc_k = compute_mcmc_alpha(pool, tb, n_mcmc_steps=n_mcmc_steps)
        rw_pool = build_reweighted_pool(pool, alpha, N_acc_k)
        results.append(estimate_observables(rw_pool, tb, alpha=alpha))

    # ---- 4. 外部数据 ----
    if args.eval_path is not None and os.path.isfile(args.eval_path):
        eval_e_b, eval_e_v, eval_m_v = load_observables_txt(args.eval_path)
        eval_m_b = eval_e_b  # beta 列共用
    else:
        eval_e_b = eval_e_v = eval_m_b = eval_m_v = None

    plot_betas = [r['beta'] for r in results]
    plot_e = [r['energy'] for r in results]
    plot_m = [r['magnetization'] for r in results]

    # ==========================================
    # 绘图部分 - PRL 单栏尺寸
    # ==========================================
    fig, ax1 = plt.subplots(figsize=(3.375, 2.5)) # 单栏宽，高度微调适合双标签

    c_eng = "#e41a1c"   # 稍微深一点的红色，PRL打印友好
    c_mag = "#377eb8"   # 稍微深一点的蓝色

    # --- 左侧 Y 轴 (Energy) ---
    ax1.set_xlabel(r"$\beta$", labelpad=3)
    ax1.set_ylabel(r"$\langle E \rangle / N$", color=c_eng, labelpad=4)
    ax1.tick_params(axis="y", labelcolor=c_eng, right=False)
    ax1.spines["left"].set_color(c_eng)     # 左侧边框设为对应颜色
    ax1.spines["left"].set_linewidth(1.0)

    if eval_e_b is not None:
        ax1.plot(eval_e_b, eval_e_v, color=c_eng, alpha=0.6, linestyle="none",
                 marker="o", markersize=3.0, markerfacecolor="none") 
    ax1.plot(plot_betas, plot_e, color=c_eng, linestyle="-", linewidth=1.5)

    # --- 右侧 Y 轴 (Magnetization) ---
    ax2 = ax1.twinx()
    ax2.set_ylabel(r"$|m|$", color=c_mag, labelpad=4)
    # 针对右轴开启 tick_params 并指定向内
    ax2.tick_params(axis="y", labelcolor=c_mag, direction="in", right=True)
    ax2.spines["right"].set_color(c_mag)    # 右侧边框设为对应颜色
    ax2.spines["right"].set_linewidth(1.0)

    if eval_m_b is not None:
        ax2.plot(eval_m_b, eval_m_v, color=c_mag, alpha=0.6, linestyle="none",
                 marker="o", markersize=3.0, markerfacecolor="none")
    ax2.plot(plot_betas, plot_m, color=c_mag, linestyle="-", linewidth=1.5)

    # 上下边框设为黑色
    ax1.spines["top"].set_color("black")
    ax1.spines["bottom"].set_color("black")
    ax2.spines["top"].set_color("black")
    ax2.spines["bottom"].set_color("black")

    # --- 自定义合并图例 ---
    # 使用灰色句柄来表示通用线型含义，摒弃带有颜色的角标，更学术化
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
    
    # 保存图片
    pdf_path = os.path.join(out_dir, "observables_prl.pdf")
    png_path = os.path.join(out_dir, "observables_prl.png")
    fig.savefig(pdf_path, format="pdf", dpi=300, bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Figures saved to:\n{pdf_path}\n{png_path}")

    # 保存 TXT
    txt_path = os.path.join(out_dir, "estimate_observables_fixed.txt")
    with open(txt_path, "w") as f:
        f.write(f"{'beta':<12} {'E/n':<15} {'|m|':<15}\n")
        f.write("-" * 45 + "\n")
        for r in results:
            f.write(f"{r['beta']:<12.6f} {r['energy']:<15.8f} {r['magnetization']:<15.8f}\n")

if __name__ == "__main__":
    main()