import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from args import args

from model_pbc_1row_sliding import BETAS
from build_sample_pool_pbc import SamplePoolBuilder


def calculate_ess(pool, target_beta):

    energies = pool['energies']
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
    # log w(x) = log p*(x) - log q_mix(x)
    log_w = log_p_target - log_q_mix  # shape (N_total,)
    # 归一化对数重要性权重
    # log w_tilde = log w - LogSumExp(log w)
    # 这里是对所有 N_total 个样本进行归一化
    log_w_norm_const = logsumexp(log_w)
    log_w_tilde = log_w - log_w_norm_const
    # 计算 ESS
    # ESS = 1 / sum( (w_tilde)^2 )
    #     = 1 / sum( exp(2 * log_w_tilde) )
    #     = exp( -LogSumExp( 2 * log_w_tilde ) )
    log_sum_sq_w_tilde = logsumexp(2.0 * log_w_tilde)
    ess = np.exp(-log_sum_sq_w_tilde)
    return ess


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


    ess_values = [calculate_ess(pool, b) for b in target_betas]    
    ess_training = [calculate_ess(pool, b) for b in BETAS]
    total_samples = len(pool['energies'])


    plt.figure(figsize=(10, 6))
    plt.plot(target_betas, ess_values, label='Mixture Importance Sampling', color='#1f77b4', linewidth=2, alpha=0.8)
    plt.scatter(BETAS, ess_training, color='red', s=40, zorder=5, label='Training Betas')

    plt.title(f'Effective Sample Size (Total Samples: {total_samples})', fontsize=16)
    plt.xlabel(r'$\beta$', fontsize=14)
    plt.ylabel(r'ESS', fontsize=14)
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.legend()

    out_file = os.path.join(args.path, "ess_analysis.png")
    plt.savefig(out_file, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {out_file}")
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(target_betas, np.array(ess_values) / total_samples, label='ESS Ratio', color='#1f77b4', linewidth=2, alpha=0.8)
    plt.scatter(BETAS, np.array(ess_training) / total_samples, color='red', s=40, zorder=5, label='Training Betas')
    plt.axhline(y=1/len(BETAS), color='gray', linestyle=':', alpha=0.6, label='Theoretical Baseline (1/K)')

    plt.title(f'ESS Efficiency vs Inverse Temperature', fontsize=16)
    plt.xlabel(r'$\beta$', fontsize=14)
    plt.ylabel(r'ESS Ratio ($ESS / N_{total}$)', fontsize=14)

    plt.ylim(0, min(1.0, max(np.array(ess_values) / total_samples) * 1.2))
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.legend()
    out_file_ratio = os.path.join(args.path, "ess_ratio_analysis.png")
    plt.savefig(out_file_ratio, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {out_file_ratio}")
    plt.close()

if __name__ == "__main__":
    main()

