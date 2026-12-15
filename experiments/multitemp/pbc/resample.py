import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from tqdm import tqdm
import math

from args import args
from model_pbc_1row_sliding import BETAS
from build_sample_pool_pbc import SamplePoolBuilder 


def metropolis_with_weights(log_weights):
    N = len(log_weights)
    perm_indices = np.random.permutation(N)
    shuffled_weights = log_weights[perm_indices]
    num_accepted = 0

    current_idx_in_perm = 0
    current_log_w = shuffled_weights[0]
    chain_indices = []
    
    for i in range(1, N):
        proposal_log_w = shuffled_weights[i]

        log_acc = proposal_log_w - current_log_w

        accept = False
        if log_acc >= 0:
            accept = True
        elif np.random.uniform(0, 1) < math.exp(log_acc):
            accept = True
            
        if accept:
            num_accepted += 1
            current_idx_in_perm = i
            current_log_w = proposal_log_w
        
        # 记录原始池子中的真实索引
        original_idx = perm_indices[current_idx_in_perm]
        chain_indices.append(original_idx)


    acc_rate = num_accepted / (N - 1)
    return acc_rate, chain_indices


def estimate_observables(pool, log_q_mix, target_beta):
    energies = pool['energies']
    configs = pool['configs']
    log_weights = -target_beta * energies - log_q_mix
    
    acc_rate, chain_indices = metropolis_with_weights(log_weights)
    chain_indices = np.array(chain_indices)
    
    chain_energies = energies[chain_indices]
    
    # 磁化强度 (Lazy compute)
    if 'mags' not in pool:
        spins = 2 * configs - 1 if configs.min() >= 0 else configs
        pool['mags'] = np.abs(np.mean(spins, axis=(1, 2)))
    chain_mags = pool['mags'][chain_indices]
    
    L = configs.shape[1]
    volume = L * L
    
    unique_count = len(np.unique(chain_indices))

    e_mean = np.mean(chain_energies) / volume
    m_mean = np.mean(chain_mags)
    
    # Cv = beta^2 * Var(E_total) / Volume
    e_var = np.var(chain_energies)
    cv = (target_beta ** 2) * e_var / volume
    
    return {
        'beta': target_beta,
        'energy': e_mean,
        'magnetization': m_mean,
        'specific_heat': cv,
        'unique_samples': unique_count,
        'acc_rate': acc_rate
    }

def main():
    if not os.path.exists(args.path):
        os.makedirs(args.path)
        
    builder = SamplePoolBuilder(args)
    pool_path = os.path.join(args.path, "sample_pool.npz")
    
    # 1. 强制重新生成 Pool (因为旧的没有 Matrix)
    need_rebuild = True
    if args.load_pool and os.path.exists(pool_path):
        try:
            pool = builder.load_sample_pool(pool_path)
            if 'log_probs_matrix' in pool:
                need_rebuild = False
            else:
                print("Pool exists but missing matrix. Rebuilding...")
        except:
            print("Error loading pool. Rebuilding...")
    
    if need_rebuild:
        print("Building new sample pool with Probability Matrix...")
        pool = builder.build_sample_pool(BETAS, samples_per_beta=10000)
        builder.save_sample_pool(pool, pool_path)
    
    # 2. 计算混合概率 Q(x)
    print("Calculating mixture proposal probabilities...")
    log_probs_matrix = pool['log_probs_matrix'] # Shape: (N, K)
    K = log_probs_matrix.shape[1]
    
   # log Q(x) = LogSumExp_k( log p(x|k) ) - log K
    log_q_mix = logsumexp(log_probs_matrix, axis=1) - np.log(K)
    
    # 3. 运行 Resampling
    beta_min, beta_max = min(BETAS), max(BETAS)
    target_betas = np.linspace(beta_min, beta_max, 46)
    
    print(f"Running Sequential MH for {len(target_betas)} temperatures...")
    results = []

    for b in tqdm(target_betas):
        results.append(estimate_observables(pool, log_q_mix, b))

    # 4. 绘图 (和之前一致)
    plot_x = [r['beta'] for r in results]
    plot_cv = [r['specific_heat'] for r in results]
    plot_u = [r['unique_samples'] for r in results]
    plot_e = [r['energy'] for r in results]
    plot_m = [r['magnetization'] for r in results]

    plt.figure(figsize=(20, 5))
    
    plt.subplot(1, 4, 1)
    plt.plot(plot_x, plot_e, '.-')
    plt.title("Energy")
    plt.grid(alpha=0.3)
    
    plt.subplot(1, 4, 2)
    plt.plot(plot_x, plot_m, '.-')
    plt.title("Magnetization")
    plt.grid(alpha=0.3)

    plt.subplot(1, 4, 3)
    plt.plot(plot_x, plot_cv, 'r.-')
    plt.title("Specific Heat")
    plt.grid(alpha=0.3)
    peak = np.argmax(plot_cv)
    plt.plot(plot_x[peak], plot_cv[peak], 'k*')
    plt.text(plot_x[peak], plot_cv[peak], f" {plot_x[peak]:.3f}")

    plt.subplot(1, 4, 4)
    plt.plot(plot_x, plot_u, 'g.-')
    plt.title("Unique Samples")
    plt.axhline(10000, color='orange', linestyle='--', alpha=0.5, label='Ideal ~10k')
    plt.grid(alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.path, "final_corrected_result.png"), dpi=150)
    print("Done.")

if __name__ == "__main__":
    main()