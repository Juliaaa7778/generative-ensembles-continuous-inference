import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from args import args

from model_pbc_1row_sliding import BETAS
from build_sample_pool_pbc import SamplePoolBuilder

def estimate_observables(pool, target_beta):
    energies = pool['energies']
    configs = pool['configs']
    log_probs_matrix = pool['log_probs_matrix']
    K = log_probs_matrix.shape[1]
    # log(N_k / N) = log(1/K) = -log(K)
    log_weight_k = -np.log(K)
    # log q_mix(x) = LogSumExp_k ( log(1/K) + log q_beta_k(x) )
    # axis=1 表示对 K 个源分布求和
    log_q_mix = logsumexp(log_probs_matrix + log_weight_k, axis=1)  # shape (N_total,)
    # 计算目标分布的非归一化对数概率 log p*(x)
    # log p*(x) = -beta * E(x)
    log_p_target = -target_beta * energies  # shape (N_total,)
    # 计算对数重要性权重 log w(x)
    log_w = log_p_target - log_q_mix  # shape (N_total,)
    w_shifted = np.exp(log_w - np.max(log_w))  # 减去最大值以防止数值溢出
    w_norm = w_shifted / np.sum(w_shifted)  # 归一化权重

    spins = 2 * configs - 1  # convert {0,1} to {-1,1}
    m_abs = np.abs(np.mean(spins, axis=(1,2)))  # shape (N_total,)
    m_mean = np.sum(w_norm * m_abs)
    e_mean = np.sum(w_norm * energies)
    e_mean_per_site = e_mean / (configs.shape[1]**2)
    e_var = np.sum(w_norm * (energies**2)) - e_mean**2
    specific_heat = (target_beta**2) * e_var / (configs.shape[1]**2)

    return {
        'beta': target_beta,
        'energy': e_mean_per_site,
        'magnetization': m_mean,
        'specific_heat': specific_heat
    }

def main():
    if not os.path.exists(args.path):
        os.makedirs(args.path)
    builder = SamplePoolBuilder(args)
    pool_path = os.path.join(args.path, "sample_pool.npz")
    if args.load_pool:
        pool = SamplePoolBuilder.load_sample_pool(pool_path)
    else:
        pool = builder.build_sample_pool(BETAS, samples_per_beta=10000)
        builder.save_sample_pool(pool, pool_path)
    beta_min, beta_max = min(BETAS), max(BETAS)
    target_betas = np.linspace(beta_min, beta_max, 100)

    results = [estimate_observables(pool, b) for b in target_betas]

    plot_betas = [r['beta'] for r in results]
    plot_energies = [r['energy'] for r in results]
    plot_mags = [r['magnetization'] for r in results]
    plot_cv = [r['specific_heat'] for r in results]

    plt.figure(figsize=(12, 4))

    plt.subplot(1,3,1)
    plt.plot(plot_betas, plot_energies, 'o-', markersize=3)
    plt.xlabel('Beta')
    plt.ylabel('Energy per site')
    plt.title('Energy')


    plt.subplot(1,3,2)
    plt.plot(plot_betas, plot_mags, 'o-', markersize=3)
    plt.xlabel('Beta')
    plt.ylabel('Magnetization')
    plt.title('Magnetization')

    plt.subplot(1,3,3)
    plt.plot(plot_betas, plot_cv, 'o-', markersize=3)
    plt.xlabel('Beta')
    plt.ylabel('Specific Heat')
    plt.title('Specific Heat')

    plt.tight_layout()
    out_file = os.path.join(args.path, "estimate_observables.png")
    plt.savefig(out_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Figure saved to {out_file}")

if __name__ == "__main__":
    main()

