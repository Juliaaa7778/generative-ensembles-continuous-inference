from pathlib import Path as _PortablePath  # repository-relative execution
import os
import argparse
import numpy as np
import torch
from scipy.special import logsumexp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from build_sample_pool_ddp import SamplePoolBuilder

# ==========================================
# PRL 样式 — 单列宽度 3.375 英寸
# ==========================================
plt.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset":   "stix",
    "font.size":          10,
    "axes.labelsize":     11,
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "legend.fontsize":    9,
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

def load_two_column_txt(path):
    """辅助函数：读取两列数据 (beta, value)"""
    try:
        data = np.loadtxt(path)
        if data.ndim == 1: 
            return data[0:1], data[1:2]
        return data[:, 0], data[:, 1]
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None, None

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

    new_energies   = []
    new_configs    = []
    new_log_probs  = []

    for k in range(K):
        n_draw = N_acc_k[k]
        if n_draw == 0:
            continue
        start = k * samples_per_beta
        replace = n_draw > samples_per_beta
        chosen = np.random.choice(samples_per_beta, size=n_draw, replace=replace)
        idx = start + chosen

        new_energies.append(energies[idx])
        new_configs.append(configs[idx])
        new_log_probs.append(log_probs_matrix[idx])

    new_energies  = np.concatenate(new_energies,  axis=0)
    new_configs   = np.concatenate(new_configs,   axis=0)
    new_log_probs = np.concatenate(new_log_probs, axis=0)

    return {
        'energies':         new_energies,
        'configs':          new_configs,
        'log_probs_matrix': new_log_probs,
        'alpha':            alpha,
    }

def estimate_observables(pool, target_beta, alpha=None):
    energies         = pool['energies']          
    configs          = pool['configs']            
    log_probs_matrix = pool['log_probs_matrix']  
    K                = log_probs_matrix.shape[1]
    L                = configs.shape[1]
    N                = L * L

    if alpha is None:
        alpha = np.ones(K) / K

    log_alpha = np.log(np.clip(alpha, 1e-300, None))          
    log_q_mix = logsumexp(
        log_probs_matrix + log_alpha[np.newaxis, :], axis=1   
    )

    log_w     = -target_beta * energies - log_q_mix
    w_shifted = np.exp(log_w - np.max(log_w))
    w_norm    = w_shifted / np.sum(w_shifted)

    spins = 2 * configs - 1
    m_abs = np.abs(np.mean(spins, axis=(1, 2)))

    m_mean = np.sum(w_norm * m_abs)
    e_mean = np.sum(w_norm * energies)
    e_var  = np.sum(w_norm * (energies ** 2)) - e_mean ** 2

    return {
        'beta':          target_beta,
        'energy':        e_mean / N,
        'magnetization': m_mean,
        'specific_heat': (target_beta ** 2) * e_var / N,
    }


def main():
    p = argparse.ArgumentParser(description="Estimate specific heat comparison")
    p.add_argument("--pool_path",        type=str,   default=None)
    p.add_argument("--model_path",       type=str,   default=None)
    p.add_argument("--device",           type=str,   default="cuda:5")
    p.add_argument("--seed",             type=int,   default=7)
    p.add_argument("--samples_per_beta", type=int,   default=2000)
    p.add_argument("--batch_size",       type=int,   default=1000)
    p.add_argument("--boundary",         type=str,   default="OBC", choices=["OBC", "PBC"])
    p.add_argument("--z2",               action="store_true")
    p.add_argument("--out_dir",          type=str,   default=None)
    
    p.add_argument("--L",                type=int,   default=64)
    p.add_argument("--patch_size",       type=int,   default=2)
    p.add_argument("--token_dim",        type=int,   default=64)
    p.add_argument("--pos_dim",          type=int,   default=256)
    p.add_argument("--n_layers",         type=int,   default=2)
    p.add_argument("--n_heads",          type=int,   default=4)

    # tnmc cv文件路径
    p.add_argument("--cv_path",          type=str,   default=str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/cv-L64.txt'))
    
    # Eval 数据文件路径和前缀
    p.add_argument("--eval_dir",         type=str,   default=str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L64_49temps_observables'))
    p.add_argument("--eval_prefix",      type=str,   default="L64_OBC_ddp_seed7")
    

    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    # 1. 加载/构建 Pool
    if args.pool_path is not None:
        pool    = SamplePoolBuilder.load_sample_pool(args.pool_path)
        out_dir = args.out_dir or os.path.dirname(args.pool_path) or "."
        L       = args.L
    elif args.model_path is not None:
        builder = SamplePoolBuilder(
            model_path=args.model_path,
            device=args.device,
            boundary=args.boundary,
            z2=args.z2,
            L=args.L, patch_size=args.patch_size,
            token_dim=args.token_dim, pos_dim=args.pos_dim,
            n_layers=args.n_layers, n_heads=args.n_heads,
        )
        pool = builder.build_sample_pool(
            samples_per_beta=args.samples_per_beta,
            batch_size=args.batch_size,
        )
        pool_path = os.path.join(
            os.path.dirname(args.model_path) or ".", "sample_pool.npz"
        )
        builder.save_sample_pool(pool, pool_path)
        print(f"INFO: Sample pool saved to {pool_path}")
        
        L       = getattr(builder, 'cfg', {}).get('L', args.L)
        out_dir = args.out_dir or os.path.dirname(args.model_path) or "."
    else:
        raise SystemExit("Must specify either --pool_path or --model_path")

    os.makedirs(out_dir, exist_ok=True)

    # 固定 n_mcmc_steps
    K = len(pool['betas'])
    samples_per_beta_pool = len(pool['energies']) // K
    n_mcmc_steps = K * samples_per_beta_pool
    print(f"INFO: Using n_mcmc_steps = {n_mcmc_steps}")

    target_betas = np.arange(0.1, 1.0 + 0.001, 0.01)

    results = []
    for tb in target_betas:
        alpha, N_total, N_acc_k = compute_mcmc_alpha(pool, tb, n_mcmc_steps=n_mcmc_steps)
        rw_pool = build_reweighted_pool(pool, alpha, N_acc_k)
        obs = estimate_observables(rw_pool, tb, alpha=alpha)
        results.append(obs)

    # --- 读取 tnmc 数据 ---
    cv_betas, cv_cvs = load_two_column_txt(args.cv_path)

    # --- 读取 eval 数据 ---
    f_cv = os.path.join(args.eval_dir, f"{args.eval_prefix}_specificheat.txt")
    eval_c_b, eval_c_v = load_two_column_txt(f_cv) if os.path.isfile(f_cv) else (None, None)

    # --- 提取 AMIS 结果并寻找最高点 ---
    plot_betas = np.array([r['beta'] for r in results])
    plot_cv = np.array([r['specific_heat'] for r in results])
    
    max_idx = np.argmax(plot_cv)
    max_beta = plot_betas[max_idx]
    max_cv_val = plot_cv[max_idx]
    print(f"INFO: Peak specific heat found at Beta = {max_beta:.4f} (Cv = {max_cv_val:.4f})")

    # ==========================================
    # 画图部分 (应用 PRL 样式)
    # ==========================================
    fig, ax = plt.subplots(figsize=(3.375, 2.5))

    # 四边框等宽纯黑，应用样式
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("black")

    # 1. tnmc 数据 
    if cv_betas is not None:
        ax.plot(cv_betas, cv_cvs, color='#555555', lw=1.2, marker='s', markersize=3.0, label='TNMC')


    # 2. Mixture IS (AMIS) - 深蓝色实线
    c_main = "#1a5fa8"
    ax.plot(plot_betas, plot_cv, color=c_main, lw=1.2, label='AMIS')

    # 3. VAN Eval 数据 
    if eval_c_b is not None:
        c_eval = "#2ca02c"
        ax.plot(eval_c_b, eval_c_v, color=c_eval, linestyle='none',
                 marker='o', markersize=3.5, markerfacecolor='white', markeredgecolor=c_eval, markeredgewidth=0.8,
                 label='VAN')

    # 4. 画最高点的红虚线 (不添加 label，不在图例中显示)
    ax.axvline(x=max_beta, color='red', linestyle='--', linewidth=1.0, alpha=0.8)

    # 坐标轴设置
    ax.set_xlabel(r"$\beta$", labelpad=3)
    ax.set_ylabel(r"Specific Heat", labelpad=4) 
    
    # 根据数据动态调整 X 轴范围
    x_min = min(plot_betas.min(), cv_betas.min() if cv_betas is not None else np.inf)
    x_max = max(plot_betas.max(), cv_betas.max() if cv_betas is not None else -np.inf)
    ax.set_xlim(x_min - 0.02, x_max + 0.02)

    # 增加 Minor Ticks
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))

    ax.grid(False)

    # 图例设置：只包含三种角标
    ax.legend(
        frameon=False,
        loc="upper right",
        handlelength=1.5,
        borderpad=0.5,
        labelspacing=0.4
    )

    plt.tight_layout(pad=0.3)

    # 分别保存为 PDF 和 PNG
    fig_pdf = os.path.join(out_dir, "specific_heat_comparison_prl.pdf")
    fig_png = os.path.join(out_dir, "specific_heat_comparison_prl.png")
    fig.savefig(fig_pdf, format="pdf", dpi=300, bbox_inches="tight")
    fig.savefig(fig_png, format="png", dpi=300, bbox_inches="tight")
    print(f"Figures saved to {fig_pdf} and {fig_png}")

    # 保存数据
    txt_path = os.path.join(out_dir, "specific_heat_data.txt")
    with open(txt_path, "w") as f:
        f.write(f"{'beta':<12} {'AMIS_Cv':<15}\n")
        f.write("-" * 28 + "\n")
        for i in range(len(target_betas)):
            f.write(f"{target_betas[i]:<12.6f} {plot_cv[i]:<15.8f}\n")
    print(f"Results saved to {txt_path}")

if __name__ == "__main__":
    main()