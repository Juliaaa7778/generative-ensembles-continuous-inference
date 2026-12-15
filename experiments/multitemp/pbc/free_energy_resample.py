import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from tqdm import tqdm
import torch

from args import args
from model_pbc_1row_sliding import BETAS
from build_sample_pool_pbc import SamplePoolBuilder 

def compute_free_energy_is(pool, log_q_mix, target_beta):
    """
    Compute free energy using Mixture Importance Sampling (Standard IS).
    This is mathematically stable and unbiased, unlike the Harmonic Mean Estimator.
    
    Z(β) = E_{x~Q} [ P(x)/Q(x) ]
    
    Args:
        pool: sample pool
        log_q_mix: log Q(x) for all samples
        target_beta: target inverse temperature
    """
    energies = pool['energies']
    configs = pool['configs']
    N_total = len(energies)
    
    # 1. 计算 Log Weights
    # log w(x) = -beta * E(x) - log Q(x)
    # 这些权重会自动处理"相关性"：不相关的样本权重会极小，自动被忽略
    log_weights = -target_beta * energies - log_q_mix
    
    # 2. 计算 Free Energy (使用 LogSumExp 保证数值稳定)
    # ln Z = LogSumExp(log_weights) - ln(N)
    log_z = logsumexp(log_weights) - np.log(N_total)
    
    # 3. 诊断指标：有效样本数 (Effective Sample Size, ESS)
    # ESS = (sum w)^2 / sum(w^2) = exp( 2*log_sum_w - log_sum_w2 )
    log_sum_w = logsumexp(log_weights)
    log_sum_w2 = logsumexp(2 * log_weights)
    log_ess = 2 * log_sum_w - log_sum_w2
    ess = np.exp(log_ess)
    
    L = configs.shape[1]
    volume = L * L
    
    # Free Energy Density
    if target_beta == 0:
        f_val = -np.log(2) 
    else:
        f_val = -log_z / (target_beta * volume)
        
    return {
        'beta': target_beta,
        'free_energy': f_val,
        'log_z': log_z,
        'ess': ess
    }

def main():
    if not os.path.exists(args.path):
        os.makedirs(args.path)
        
    builder = SamplePoolBuilder(args)
    pool_path = os.path.join(args.path, "sample_pool.npz")
    
    # 加载 Sample Pool
    if args.load_pool and os.path.exists(pool_path):
        print("Loading sample pool...")
        pool = builder.load_sample_pool(pool_path)
    else:
        print("Building new sample pool...")
        # 建议总样本量大一些，比如 10个beta * 10000 = 10w
        pool = builder.build_sample_pool(BETAS, samples_per_beta=10000)
        builder.save_sample_pool(pool, pool_path)
    
    if 'log_probs_matrix' not in pool:
        raise ValueError("Pool missing 'log_probs_matrix'. Please rebuild.")

    # 计算混合概率 Q(x)
    print("Calculating mixture proposal probabilities...")
    log_probs_matrix = pool['log_probs_matrix'] 
    K = log_probs_matrix.shape[1]
    log_q_mix = logsumexp(log_probs_matrix, axis=1) - np.log(K)
    
    # 设置计算点
    target_betas = np.linspace(0.1, 1.0, 46)
    
    print(f"Computing free energy for {len(target_betas)} points using Importance Sampling...")
    
    results = []
    for b in tqdm(target_betas):
        results.append(compute_free_energy_is(pool, log_q_mix, b))

    # 提取数据
    betas = np.array([r['beta'] for r in results])
    free_energies = np.array([r['free_energy'] for r in results])
    ess_vals = np.array([r['ess'] for r in results])

    # ==========================================
    # 绘图
    # ==========================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 图 1: Free Energy
    ax1 = axes[0]
    ax1.plot(betas, free_energies, 'b.-', linewidth=2)
    ax1.set_xlabel('Inverse Temperature β', fontsize=12)
    ax1.set_ylabel('Free Energy Density F', fontsize=12)
    ax1.set_title('Variational Free Energy Surface', fontsize=14, fontweight='bold')
    ax1.grid(alpha=0.3)
    
    # 理论趋势参考：F 应该随 beta 单调变化 (除了相变点附近可能有折点)
    # 这条曲线应该是平滑的
    
    # 图 2: Effective Sample Size
    ax2 = axes[1]
    ax2.plot(betas, ess_vals, 'g.-', label='ESS')
    ax2.set_xlabel('Inverse Temperature β', fontsize=12)
    ax2.set_ylabel('Effective Sample Size', fontsize=12)
    ax2.set_title('Sampling Quality (ESS)', fontsize=14, fontweight='bold')
    ax2.set_yscale('log') # ESS 通常变化范围大，用对数轴看更清晰
    ax2.grid(alpha=0.3, which='both')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.path, "free_energy_smooth.png"), dpi=150)
    print(f"Done. Plot saved.")

if __name__ == "__main__":
    main()