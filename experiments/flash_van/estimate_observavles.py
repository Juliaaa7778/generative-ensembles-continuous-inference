from pathlib import Path as _PortablePath  # repository-relative execution
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy.special import logsumexp

from build_sample_pool_ddp import SamplePoolBuilder

def load_two_column_txt(path):
    """辅助函数：读取两列数据 (beta, value)"""
    try:
        data = np.loadtxt(path)
        if data.ndim == 1: # 只有一行的情况
            return data[0:1], data[1:2]
        return data[:, 0], data[:, 1]
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None, None


def compute_mcmc_alpha(pool, target_beta, n_mcmc_steps=92000):
    """
    Run MH MCMC on the full sample pool (all K*samples_per_beta configs)
    to estimate alpha_k(beta) = N_acc_k / N_total for each training temperature k.
    """
    energies         = pool['energies']          # (N_pool,)
    log_probs_matrix = pool['log_probs_matrix']  # (N_pool, K)
    K                = log_probs_matrix.shape[1]
    N_pool           = len(energies)
    samples_per_beta = N_pool // K               # samples per training temperature

    # Uniform q_mix for proposal evaluation
    log_q_mix = logsumexp(log_probs_matrix - np.log(K), axis=1)  # (N_pool,)
    log_w     = -target_beta * energies - log_q_mix               # (N_pool,)

    # Run MH chain for n_mcmc_steps steps, starting from a random config
    current_idx = np.random.randint(N_pool)
    accepted_indices = []  # store pool indices of accepted states

    log_rand = np.log(np.random.rand(n_mcmc_steps))
    proposals = np.random.randint(0, N_pool, size=n_mcmc_steps)

    for i in range(n_mcmc_steps):
        prop = proposals[i]
        log_ratio = log_w[prop] - log_w[current_idx]
        if log_ratio >= 0 or log_rand[i] < log_ratio:
            current_idx = prop
        accepted_indices.append(current_idx)

    accepted_indices = np.array(accepted_indices, dtype=np.int32)
    N_total = len(accepted_indices)  # = n_mcmc_steps (every step records current)

    # Determine which training temperature k each accepted sample belongs to
    k_of_sample = accepted_indices // samples_per_beta  # (N_total,)
    k_of_sample = np.clip(k_of_sample, 0, K - 1)

    N_acc_k = np.bincount(k_of_sample, minlength=K)  # (K,)
    alpha    = N_acc_k / N_total                       # (K,), sums to 1

    return alpha, N_total, N_acc_k

def build_reweighted_pool(pool, alpha, N_acc_k):
    """
    For each training temperature k, randomly draw N_acc_k samples
    from the original samples of that temperature.
    Concatenate into a new pool of size N_total = sum(N_acc_k).
    """
    energies         = pool['energies']          # (N_pool,)
    configs          = pool['configs']            # (N_pool, L, L)
    log_probs_matrix = pool['log_probs_matrix']  # (N_pool, K)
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
    """
    Compute energy, magnetization, specific heat via importance sampling.
    """
    energies         = pool['energies']          # (M,)
    configs          = pool['configs']            # (M, L, L)
    log_probs_matrix = pool['log_probs_matrix']  # (M, K)
    K                = log_probs_matrix.shape[1]
    L                = configs.shape[1]
    N                = L * L

    if alpha is None:
        alpha = np.ones(K) / K

    log_alpha = np.log(np.clip(alpha, 1e-300, None))          # (K,)
    log_q_mix = logsumexp(
        log_probs_matrix + log_alpha[np.newaxis, :], axis=1   # (M,)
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
    p = argparse.ArgumentParser(description="Estimate observables from sample pool")
    p.add_argument("--pool_path",        type=str,   default=None)
    p.add_argument("--model_path",       type=str,   default=None)
    p.add_argument("--device",           type=str,   default="cuda:1")
    p.add_argument("--seed",             type=int,   default=7)
    p.add_argument("--samples_per_beta", type=int,   default=10000)
    p.add_argument("--batch_size",       type=int,   default=1000)
    p.add_argument("--boundary",         type=str,   default="OBC", choices=["OBC", "PBC"])
    p.add_argument("--z2",               action="store_true")
    p.add_argument("--n_targets",        type=int,   default=100) # 仍保留作兼容，但下方使用分段
    p.add_argument("--n_mcmc_steps",     type=int,   default=None)
    p.add_argument("--beta_min",         type=float, default=None)
    p.add_argument("--beta_max",         type=float, default=None)
    p.add_argument("--out_dir",          type=str,   default=None)
    
    # 补充的新模型参数
    p.add_argument("--L",                type=int,   default=64)
    p.add_argument("--patch_size",       type=int,   default=2)
    p.add_argument("--token_dim",        type=int,   default=128)
    p.add_argument("--pos_dim",          type=int,   default=128)
    p.add_argument("--n_layers",         type=int,   default=4)
    p.add_argument("--n_heads",          type=int,   default=4)

    # 硬编码用的外部评估文件路径前缀和目录
    p.add_argument("--eval_dir",         type=str,   default=str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/L64_49temps_observables'))
    p.add_argument("--eval_prefix",      type=str,   default="L64_OBC_ddp_seed7")

    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    # ---- 1. 加载或构建 Pool 并保存 --------------------------------------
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
        # 保存样本池逻辑
        pool_path = os.path.join(
            os.path.dirname(args.model_path) or ".", "sample_pool.npz"
        )
        builder.save_sample_pool(pool, pool_path)
        print(f"INFO: Sample pool saved to {pool_path}")
        
        # 安全获取 L
        L       = getattr(builder, 'cfg', {}).get('L', args.L)
        out_dir = args.out_dir or os.path.dirname(args.model_path) or "."
    else:
        raise SystemExit("Must specify either --pool_path or --model_path")

    os.makedirs(out_dir, exist_ok=True)

    # ---- 动态设置 n_mcmc_steps ----
    if args.n_mcmc_steps is None or args.n_mcmc_steps <= 0:
        K = len(pool['betas'])
        samples_per_beta_pool = len(pool['energies']) // K
        n_mcmc_steps = K * samples_per_beta_pool
        print(f"INFO: Setting n_mcmc_steps = K * samples_per_beta = {K} * {samples_per_beta_pool} = {n_mcmc_steps}")
    else:
        n_mcmc_steps = args.n_mcmc_steps

    # ---- 2. 分段设置 Target Betas ---------------------------------------
    training_betas = pool['betas']
    b_min = args.beta_min if args.beta_min is not None else training_betas.min()
    b_max = args.beta_max if args.beta_max is not None else training_betas.max()

    # 1. 稀疏区：最小值 到 0.42 (40个点)
    t1 = np.linspace(b_min, 0.42, 40, endpoint=False)
    # 2. 密集区：0.42 到 0.46 (20个点)
    t2 = np.linspace(0.42, 0.46, 20, endpoint=False)
    # 3. 稀疏区：0.46 到 最大值 (60个点)
    t3 = np.linspace(0.46, b_max, 60)

    target_betas = np.concatenate([t1, t2, t3])
    target_betas = np.sort(np.unique(target_betas))
    print(f"INFO: Evaluating on {len(target_betas)} piecewise target betas.")

    # ---- 3. 计算 IS 观测量 ----------------------------------------------
    results = []
    for i, tb in enumerate(target_betas):
        alpha, N_total, N_acc_k = compute_mcmc_alpha(pool, tb, n_mcmc_steps=n_mcmc_steps)
        rw_pool = build_reweighted_pool(pool, alpha, N_acc_k)
        obs = estimate_observables(rw_pool, tb, alpha=alpha)
        results.append(obs)

    # ---- 4. 加载外部评估文件（硬编码路径）-------------------------------
    eval_dir = args.eval_dir
    prefix = args.eval_prefix

    f_energy = os.path.join(eval_dir, f"{prefix}_energy.txt")
    f_mag = os.path.join(eval_dir, f"{prefix}_magnetization.txt")
    f_cv = os.path.join(eval_dir, f"{prefix}_specificheat.txt")

    eval_e_b, eval_e_v = load_two_column_txt(f_energy) if os.path.isfile(f_energy) else (None, None)
    eval_m_b, eval_m_v = load_two_column_txt(f_mag) if os.path.isfile(f_mag) else (None, None)
    eval_c_b, eval_c_v = load_two_column_txt(f_cv) if os.path.isfile(f_cv) else (None, None)

    # ---- 5. 绘图（包含训练点数据）---------------------------------------
    plot_betas = [r['beta'] for r in results]
    plot_e = [r['energy'] for r in results]
    plot_m = [r['magnetization'] for r in results]
    plot_cv = [r['specific_heat'] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    interp_kw = dict(color='steelblue', linewidth=1.8, label='Mixture IS (interpolated)')
    eval_kw = dict(color='darkorange', alpha=0.8, linewidth=1.2, linestyle='--',
                   marker='o', markersize=4, markerfacecolor='none', markeredgewidth=1.2,
                   label='Per-temp evaluation')

    # Energy
    axes[0].plot(plot_betas, plot_e, **interp_kw)
    if eval_e_b is not None:
        axes[0].plot(eval_e_b, eval_e_v, **eval_kw)
    axes[0].set_title('Energy')
    axes[0].set_xlabel('Beta')
    axes[0].set_ylabel('Energy per site')
    axes[0].legend(fontsize=8)

    # Magnetization
    axes[1].plot(plot_betas, plot_m, **interp_kw)
    if eval_m_b is not None:
        axes[1].plot(eval_m_b, eval_m_v, **eval_kw)
    axes[1].set_title('Magnetization')
    axes[1].set_xlabel('Beta')
    axes[1].set_ylabel('Magnetization')
    axes[1].legend(fontsize=8)

    # Specific Heat
    axes[2].plot(plot_betas, plot_cv, **interp_kw)
    if eval_c_b is not None:
        axes[2].plot(eval_c_b, eval_c_v, **eval_kw)
    # 添加 beta = 0.4406 竖线
    axes[2].axvline(x=0.4406, color='red', linestyle='--', linewidth=1.2,
                    alpha=0.7, label='beta = 0.4406')
    axes[2].set_title('Specific Heat')
    axes[2].set_xlabel('Beta')
    axes[2].set_ylabel('Specific Heat')
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    fig_path = os.path.join(out_dir, "test2.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to {fig_path}")

    # ---- 保存数值结果 ----
    txt_path = os.path.join(out_dir, "estimate_observables_fixed.txt")
    with open(txt_path, "w") as f:
        f.write(f"{'beta':<12} {'E/n':<15} {'|m|':<15} {'C_v':<15}\n")
        f.write("-" * 57 + "\n")
        for r in results:
            f.write(f"{r['beta']:<12.6f} {r['energy']:<15.8f} "
                    f"{r['magnetization']:<15.8f} {r['specific_heat']:<15.8f}\n")
    print(f"Results saved to {txt_path}")

if __name__ == "__main__":
    main()