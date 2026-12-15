import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from build_sample_pool_pbc import SamplePoolBuilder
from args import args
from model_pbc_1row_sliding import BETAS

def calculate_log_q_mix(log_probs_matrix):
    """
    计算混合分布的对数概率: log(q_mix) = log(1/K * sum(exp(log_q_k)))
    Args:
        log_probs_matrix: 形状为 (N_total, K) 的矩阵
    Returns:
        log_q_mix: 形状为 (N_total,) 的数组
    """
    K = log_probs_matrix.shape[1]
    # 使用 logsumexp 防止数值溢出
    log_q_mix = logsumexp(log_probs_matrix, axis=1) - np.log(K)
    return log_q_mix

def metropolis_hastings_resample(log_q_mix, energy, target_beta):
    """
    执行 Metropolis-Hastings 采样
    """
    num_samples = len(log_q_mix)

    indices = np.random.permutation(num_samples)
    shuffled_log_q = log_q_mix[indices]
    shuffled_energy = energy[indices]

    log_weights = -target_beta * shuffled_energy - shuffled_log_q

    current_idx = 0
    num_accepted = 0

    accepted_indices_of_indices = np.zeros(num_samples, dtype=np.int32)
    accepted_indices_of_indices[0] = current_idx

    random_vals = np.log(np.random.rand(num_samples))

    for i in range(1, num_samples):
        log_accept_ratio = log_weights[i] - log_weights[current_idx]

        if log_accept_ratio >= 0 or random_vals[i] < log_accept_ratio:
            current_idx = i
            num_accepted += 1
        accepted_indices_of_indices[i] = current_idx
        
    acc_rate = num_accepted / (num_samples - 1)

    final_pool_indices = indices[accepted_indices_of_indices]
    unique_count = len(np.unique(final_pool_indices))
    
    return acc_rate, final_pool_indices, unique_count

if __name__ == "__main__":
    # 1. 加载或构建样本池
    # 假设你已经保存了 sample_pool.npz

    if not os.path.exists(args.path):
        os.makedirs(args.path)
    builder = SamplePoolBuilder(args)
    pool_path = os.path.join(args.path, "sample_pool.npz")
    if args.load_pool:
        pool = SamplePoolBuilder.load_sample_pool(pool_path)
    else:
        pool = builder.build_sample_pool(BETAS, samples_per_beta=10000)
        builder.save_sample_pool(pool, pool_path)
    
    log_q_mix = calculate_log_q_mix(pool['log_probs_matrix'])
    energies = pool['energies']
    print(f"Sample pool size: {len(energies)}")
    print(f"Training betas: {pool['betas']}")

    beta_min, beta_max = min(BETAS), max(BETAS)
    target_betas = np.linspace(beta_min, beta_max, 50)

    all_results = []

    for beta in target_betas:
        acc_rate, final_idx, unique_cnt = metropolis_hastings_resample(log_q_mix, energies, beta)

        all_results.append({
            'beta': beta,
            'acc_rate': acc_rate,
            'unique_count': unique_cnt,
        })
        print(f"Beta: {beta:.4f} | Acc: {acc_rate:.2f} | Unique: {unique_cnt}")

    betas_plot = [r['beta'] for r in all_results]
    uniques = [r['unique_count'] for r in all_results]
    acc_rates = [r['acc_rate'] for r in all_results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(betas_plot, uniques, 'o-', markersize=4, label='Mixture MCMC')
    # 方法 1
    training_unique_samples = [10000] * len(BETAS)  # 在训练点接收率为1，所以unique samples = 10000
    axes[0].scatter(BETAS, training_unique_samples, 
                   color='red', s=50, marker='o', 
                   label='Single-temperature (trained points only)',
                   zorder=5, edgecolors='darkred', linewidths=1.5)
    

    axes[0].set_xlabel(r'$\beta$', fontsize=12)
    axes[0].set_ylabel('Unique Samples', fontsize=12)
    axes[0].set_title('Unique Configurations vs Target Beta', fontsize=13)
    axes[0].legend(loc='best', fontsize=10)
    axes[0].grid(True, alpha=0.3, linestyle='--')
    '''
    for b in BETAS:
        axes[0].axvline(b, color='red', linestyle='--', alpha=0.3)
    '''
    axes[1].plot(betas_plot, acc_rates, 'o-', markersize=4, color='orange')
    axes[1].set_xlabel(r'$\beta$')
    axes[1].set_ylabel('Acceptance Rate')
    axes[1].set_title('MCMC Acceptance Rate vs Target Beta')
    '''
    for b in BETAS:
        axes[1].axvline(b, color='red', linestyle='--', alpha=0.3)
    '''
    plt.tight_layout()
    out_file = os.path.join(args.path, "MCMC_analysis.png")
    plt.savefig(out_file, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {out_file}")
