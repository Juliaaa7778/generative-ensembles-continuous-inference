"""
Compare relative errors of free energy at the 69 training beta points for L=64 (OBC):
    1. VAN           - trained variational free energy (seed 11, from txt file)
    2. Uniform AMIS  - MIS reweighting with fixed alpha_k = 1/K
    3. MH-adaptive AMIS - MIS reweighting with target-adaptive alpha_k(beta)
                          estimated by MH chain on index space of the sample pool

All three are evaluated at the same 69 beta anchors (L=64, delta_s=1.0).

Expected outcome:
    rel_err(MH-AMIS) < rel_err(Uniform AMIS) < rel_err(VAN)
"""
from pathlib import Path as _PortablePath  # repository-relative execution

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from tqdm import tqdm

# ==========================================
# NeurIPS 附录小图样式 (与 appendix rel_err 图一致)
# ==========================================
plt.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset":   "stix",
    "font.size":          9,
    "axes.labelsize":     10,
    "xtick.labelsize":    8,
    "ytick.labelsize":    8,
    "legend.fontsize":    8,
    "xtick.direction":    "in",
    "ytick.direction":    "in",
    "xtick.top":          False,
    "ytick.right":        False,
    "xtick.major.size":   3.2,
    "xtick.minor.size":   2.0,
    "ytick.major.size":   3.2,
    "ytick.minor.size":   2.0,
    "xtick.major.width":  0.7,
    "ytick.major.width":  0.7,
    "axes.linewidth":     0.7,
    "axes.edgecolor":     "black",
    "lines.linewidth":    1.0,
    "lines.markersize":   3.2,
})


# ==========================================
# 工具函数
# ==========================================
def calc_relative_error(f_exact, f):
    return np.abs(f_exact - f) / np.abs(f_exact)


# ==========================================
# Uniform-weight AMIS (classical MIS with alpha_k = 1/K)
# ==========================================
def calculate_free_energy_uniform(pool, target_betas, L):
    """
    log q_mix(sigma) = logsumexp_k [ log q_k(sigma) - log(K) ]
    log Z_hat(beta) = logsumexp_j [ -beta * E_j - log q_mix(sigma_j) ] - log(N)
    f(beta) = - log Z_hat / (beta * L^2)
    """
    energies         = pool['energies']            # (N,)
    log_probs_matrix = pool['log_probs_matrix']    # (N, K)
    K                = log_probs_matrix.shape[1]
    N_total          = energies.shape[0]

    log_q_mix = logsumexp(log_probs_matrix - np.log(K), axis=1)   # (N,)

    f_uniform = []
    print(f"\nCalculating free energy (Uniform-weight AMIS) at {len(target_betas)} betas ...")
    for beta_t in tqdm(target_betas):
        log_w      = -beta_t * energies - log_q_mix
        log_z_hat  = logsumexp(log_w) - np.log(N_total)
        f_beta     = -(1.0 / (beta_t * L ** 2)) * log_z_hat
        f_uniform.append(f_beta)
    return np.array(f_uniform)


# ==========================================
# MH-adaptive AMIS (target-adaptive alpha_k)
# ==========================================
def compute_mcmc_alpha(pool, target_beta, n_mcmc_steps, rng):
    """
    Independence-proposal MH on the pool's index space with uniform auxiliary weight
        log w_j = -beta * E_j - log q_mix_uniform(sigma_j)
    Returns
    -------
    alpha    : (K,) normalized dwell fractions
    N_acc_k  : (K,) dwell counts per anchor temperature
    """
    energies         = pool['energies']
    log_probs_matrix = pool['log_probs_matrix']
    K                = log_probs_matrix.shape[1]
    N_pool           = energies.shape[0]
    samples_per_beta = N_pool // K

    log_q_mix = logsumexp(log_probs_matrix - np.log(K), axis=1)
    log_w     = -target_beta * energies - log_q_mix

    current_idx = rng.integers(N_pool)
    log_rand    = np.log(rng.random(n_mcmc_steps))
    proposals   = rng.integers(0, N_pool, size=n_mcmc_steps)
    recorded    = np.empty(n_mcmc_steps, dtype=np.int64)

    for i in range(n_mcmc_steps):
        prop      = proposals[i]
        log_ratio = log_w[prop] - log_w[current_idx]
        if log_ratio >= 0 or log_rand[i] < log_ratio:
            current_idx = prop
        recorded[i] = current_idx

    k_labels = np.clip(recorded // samples_per_beta, 0, K - 1)
    N_acc_k  = np.bincount(k_labels, minlength=K)
    alpha    = N_acc_k / n_mcmc_steps
    return alpha, N_acc_k


def build_reweighted_pool(pool, N_acc_k, rng):
    """Draw N_acc_k[k] samples from each anchor sub-pool."""
    energies         = pool['energies']
    log_probs_matrix = pool['log_probs_matrix']
    K                = log_probs_matrix.shape[1]
    N_pool           = energies.shape[0]
    samples_per_beta = N_pool // K

    new_e, new_lp = [], []
    for k in range(K):
        n_draw = int(N_acc_k[k])
        if n_draw == 0:
            continue
        start   = k * samples_per_beta
        replace = n_draw > samples_per_beta
        chosen  = rng.choice(samples_per_beta, size=n_draw, replace=replace)
        idx     = start + chosen

        new_e.append(energies[idx])
        new_lp.append(log_probs_matrix[idx])

    return {
        'energies':         np.concatenate(new_e,  axis=0),
        'log_probs_matrix': np.concatenate(new_lp, axis=0),
    }


def calculate_free_energy_adaptive(pool, target_betas, L, n_mcmc_steps, seed=42):
    """
    For each target beta:
      1) MH on index space -> alpha_k
      2) draw reweighted sub-pool of size N_total
      3) log q_mix_adaptive = logsumexp_k [ log_alpha_k + log q_k ]
      4) log Z_hat = logsumexp_j (-beta*E_j - log q_mix_adaptive_j) - log(M)
      5) f = -log Z_hat / (beta L^2)
    """
    rng = np.random.default_rng(seed)
    f_adaptive = []
    print(f"\nCalculating free energy (MH-adaptive AMIS) at {len(target_betas)} betas ...")
    for beta_t in tqdm(target_betas):
        alpha, N_acc_k = compute_mcmc_alpha(pool, beta_t, n_mcmc_steps, rng)
        rw_pool        = build_reweighted_pool(pool, N_acc_k, rng)

        energies_rw  = rw_pool['energies']
        log_probs_rw = rw_pool['log_probs_matrix']
        M            = energies_rw.shape[0]

        log_alpha = np.log(np.clip(alpha, 1e-300, None))
        log_q_mix = logsumexp(log_probs_rw + log_alpha[np.newaxis, :], axis=1)
        log_w     = -beta_t * energies_rw - log_q_mix
        log_Z_hat = logsumexp(log_w) - np.log(M)
        f_beta    = -(1.0 / (beta_t * L ** 2)) * log_Z_hat
        f_adaptive.append(f_beta)
    return np.array(f_adaptive)


# ==========================================
# Main
# ==========================================
def main():
    # ----- 配置 ------------------------------------------------------
    L = 64
    seed = 11  # VAN 和 MH 都用同一个 seed 以保持一致

    # 69 个训练 beta 点 (作为横坐标)
    beta_file = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'kacward_legacy/selected_betas_L64.txt')

    # 精确解参考
    exact_file = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'kacward_legacy/output/L64_exact.txt')

    # VAN seed 11 训练后在 69 个点的 free energy
    van_file = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L64_observables_2/L64_OBC_multitemp_seed11_vfe_multitemp.txt')

    # 样本池
    pool_path = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L64_observables_2/sample_pool.npz')

    # 输出目录
    out_dir = "."

    # ----- 1) 读取 69 个目标 beta -------------------------------------
    target_betas = np.loadtxt(beta_file, comments="#")
    print(f"Loaded {len(target_betas)} target betas from {beta_file}")
    print(f"  range: [{target_betas.min():.4f}, {target_betas.max():.4f}]")

    # ----- 2) 读取精确解 ---------------------------------------------
    # exact_data: 每行 (idx, beta, ?, f_exact, ...); 与附录代码保持一致
    exact_data = np.loadtxt(exact_file)
    beta_exact = exact_data[:, 1]
    f_exact    = exact_data[:, 3]

    # 与 target_betas 对齐 (假设两者已经是相同的 69 个 beta,
    # 否则用最近邻匹配保证安全)
    if len(beta_exact) == len(target_betas) and np.allclose(beta_exact, target_betas, atol=1e-4):
        f_exact_aligned = f_exact
    else:
        print("WARNING: beta_exact and target_betas mismatch; using nearest-neighbor match.")
        f_exact_aligned = np.array([
            f_exact[np.argmin(np.abs(beta_exact - b))] for b in target_betas
        ])

    # ----- 3) 读取 VAN seed 11 结果 -----------------------------------
    df_van = pd.read_csv(van_file, sep=r"\s+", header=None, comment='#')
    f_van  = df_van.iloc[:, 1].values
    assert len(f_van) == len(target_betas), \
        f"VAN data has {len(f_van)} entries but expected {len(target_betas)}"

    # ----- 4) 读取样本池 ----------------------------------------------
    print(f"\nLoading sample pool from {pool_path} ...")
    pool_npz = np.load(pool_path, allow_pickle=True)
    pool = {
        'energies':         np.asarray(pool_npz['energies']),
        'log_probs_matrix': np.asarray(pool_npz['log_probs_matrix']),
    }
    K = pool['log_probs_matrix'].shape[1]
    samples_per_beta = pool['energies'].shape[0] // K
    print(f"  K = {K} anchors, samples_per_beta = {samples_per_beta}, "
          f"N_total = {pool['energies'].shape[0]}")

    # ----- 5) 计算 Uniform AMIS --------------------------------------
    f_uniform = calculate_free_energy_uniform(pool, target_betas, L)

    # ----- 6) 计算 MH-adaptive AMIS ----------------------------------
    n_mcmc_steps = K * samples_per_beta    # = N_total, same rule as ddp code
    print(f"\nn_mcmc_steps per beta = K * samples_per_beta = {n_mcmc_steps}")
    f_adaptive = calculate_free_energy_adaptive(
        pool, target_betas, L, n_mcmc_steps=n_mcmc_steps, seed=seed
    )

    # ----- 7) 相对误差 ------------------------------------------------
    rel_van      = calc_relative_error(f_exact_aligned, f_van)
    rel_uniform  = calc_relative_error(f_exact_aligned, f_uniform)
    rel_adaptive = calc_relative_error(f_exact_aligned, f_adaptive)

    print("\n=== Summary (mean / median relative error) ===")
    print(f"VAN          : mean={rel_van.mean():.3e}  median={np.median(rel_van):.3e}")
    print(f"Uniform AMIS : mean={rel_uniform.mean():.3e}  median={np.median(rel_uniform):.3e}")
    print(f"MH-AMIS      : mean={rel_adaptive.mean():.3e}  median={np.median(rel_adaptive):.3e}")

    # ----- 8) 保存数值结果 -------------------------------------------
    np.savetxt(
        f"{out_dir}/relative_error_three_methods.txt",
        np.column_stack([target_betas, rel_van, rel_uniform, rel_adaptive]),
        header="beta  rel_err_VAN  rel_err_Uniform_AMIS  rel_err_MH_AMIS",
        fmt="%.6e",
    )

    # ==========================================
    # 绘图 — 附录紧凑尺寸 (3.2 x 2.2 in)
    # ==========================================
    fig, ax = plt.subplots(figsize=(3.2, 2.2))
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("black")

    # 三种颜色，区分度高且 print-friendly
    c_van      = "#2e7d32"   # 绿 (与附录 VAN 图一致)
    c_uniform  = "#e8751a"   # 橙
    c_adaptive = "#1565c0"   # 蓝

    ax.plot(
        target_betas, rel_van,
        "-o", color=c_van,
        markerfacecolor=c_van, markeredgecolor=c_van, markeredgewidth=0.4,
        linewidth=0.9, markersize=2.2, zorder=3,
        label="VAN",
    )
    ax.plot(
        target_betas, rel_uniform,
        "-s", color=c_uniform,
        markerfacecolor=c_uniform, markeredgecolor=c_uniform, markeredgewidth=0.4,
        linewidth=0.9, markersize=2.2, zorder=4,
        label="MIS",
    )
    ax.plot(
        target_betas, rel_adaptive,
        "-^", color=c_adaptive,
        markerfacecolor=c_adaptive, markeredgecolor=c_adaptive, markeredgewidth=0.4,
        linewidth=0.9, markersize=2.4, zorder=5,
        label="AMIS",
    )

    ax.set_xlabel(r"$\beta$", labelpad=2)
    ax.set_ylabel(
        r"$\vert f - f_{\mathrm{exact}} \vert / \vert f_{\mathrm{exact}} \vert$",
        labelpad=3,
    )
    ax.set_yscale("log")
    ax.set_xlim(target_betas.min() - 0.01, target_betas.max() + 0.01)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))

    ax.grid(False)
    ax.legend(frameon=False, loc="best", handlelength=1.5, borderaxespad=0.4)

    plt.tight_layout(pad=0.2)

    pdf_path = f"{out_dir}/relative_error_three_methods.pdf"
    png_path = f"{out_dir}/relative_error_three_methods.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved: {pdf_path}")
    print(f"Saved: {png_path}")
    print(f"Saved: {out_dir}/relative_error_three_methods.txt")


if __name__ == "__main__":
    main()