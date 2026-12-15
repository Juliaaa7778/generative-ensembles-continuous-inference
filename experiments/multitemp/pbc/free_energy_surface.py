from __future__ import division
import os
import numpy as np
from math import fsum
from numpy import (
    arccosh,
    arctanh,
    cos,
    cosh,
    exp,
    log,
    pi,
    sinh,
    sqrt,
)
from scipy.special import logsumexp

import torch

from tqdm import tqdm
import matplotlib.pyplot as plt
from args import args
from build_sample_pool_pbc import SamplePoolBuilder

def h(j, beta):
    return beta * j


def h_star(j, beta):
    return arctanh(exp(-2 * beta * j))


def gamma(n, j, beta, r):
    return arccosh(
        cosh(2 * h_star(j, beta)) * cosh(2 * h(j, beta)) -
        sinh(2 * h_star(j, beta)) * sinh(2 * h(j, beta)) * cos(r * pi / n))


def calculate_exact_lnZ(n, j, beta):
    # 临界 beta 值 (约 0.44068)
    beta_c = 0.5 * log(1 + sqrt(2))
    
    # 判定 Kaufman 解第四项的符号
    # T > Tc (beta < beta_c) 时为 -1，T < Tc 时为 +1
    s = 1 if beta > beta_c else -1
    
    # 计算四个扇区的贡献 (注意项的顺序，确保符号加载到 Even-Sinh 项上)
    # Z_odd: 2*r + 1, Z_even: 2*r
    z_even_cosh = fsum([log(2 * cosh(n / 2 * gamma(n, j, beta, 2 * r))) for r in range(n)])
    z_even_sinh = fsum([log(2 * sinh(n / 2 * gamma(n, j, beta, 2 * r))) for r in range(n)]) # 这一项需要符号
    z_odd_cosh  = fsum([log(2 * cosh(n / 2 * gamma(n, j, beta, 2 * r + 1))) for r in range(n)])
    z_odd_sinh  = fsum([log(2 * sinh(n / 2 * gamma(n, j, beta, 2 * r + 1))) for r in range(n)])

    # 使用 logsumexp 的 b 参数处理减法
    # Z = 1/2 * factor * (Z_odd_cosh + Z_odd_sinh + Z_even_cosh + s * Z_even_sinh)
    log_sum_part = logsumexp(
        [z_odd_cosh, z_odd_sinh, z_even_cosh, z_even_sinh],
        b=[1, 1, 1, s]
    )

    return -log(2) + 0.5 * n**2 * log(2 * sinh(2 * h(j, beta))) + log_sum_part


   
def calculate_free_energy_surface(pool, target_betas, L, device):
    energies = torch.from_numpy(pool['energies']).to(device)
    log_p_matrix = torch.from_numpy(pool['log_probs_matrix']).to(device)
    K = log_p_matrix.shape[1]
    N_total = energies.shape[0]

    log_nk_n = -np.log(K)  # assuming uniform sampling across K temperatures
    log_q_mix = torch.logsumexp(log_p_matrix + log_nk_n, dim=1)  # shape (N_total,)
    free_energies = []
    print("Calculating free energy surface...")

    for beta_t in tqdm(target_betas):
        log_w = -beta_t * energies - log_q_mix  
        log_z_hat = torch.logsumexp(log_w, dim=0) - np.log(N_total)
        f_beta = -(1.0 / (beta_t * L**2)) * log_z_hat
        free_energies.append(f_beta.item())
    return np.array(free_energies)

if __name__ == "__main__":    
    L = args.L
    BETAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    torch.manual_seed(args.seed)
    pool_path = os.path.join(args.path, "sample_pool.npz")
    builder = SamplePoolBuilder(args)

    if args.load_pool:
        sample_pool = builder.load_sample_pool(pool_path)
    else:
        sample_pool = builder.build_sample_pool(BETAS, samples_per_beta=10000)
        builder.save_sample_pool(sample_pool, pool_path)

    target_betas = np.linspace(0.1, 1.0, 50)
    f_mis = calculate_free_energy_surface(sample_pool, target_betas, L, args.device)
    f_training = calculate_free_energy_surface(sample_pool, BETAS, L, args.device)   
    f_exact = []
    print("Calculating Exact Solution (Kac-Ward)...")
    j = 1
    for b in tqdm(target_betas):
        lnZ_exact = calculate_exact_lnZ(L, j, b)
        f_exact.append(-lnZ_exact / (L**2) / b)
    f_exact = np.array(f_exact)

    plt.figure(figsize=(10, 6))
    plt.plot(target_betas, f_exact, 'k--', label = 'Exact (Kauffman)', linewidth=2, alpha=0.7)
    plt.plot(target_betas, f_mis, label = 'Mixture Importance Sampling', alpha=0.8)
    plt.scatter(BETAS, f_training, color='red', s=40, zorder =5, label='Training Betas')
    plt.xlabel(r'$\beta$', fontsize=14)
    plt.ylabel(r'Free Energy per site $f(\beta)$', fontsize=14)
    plt.title(f'Comparison: MIS vs Exact Solution (L={L})', fontsize=16)
    plt.legend()
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.savefig(os.path.join(args.path, 'free_energy_surface.png'), dpi=150, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 3))
    plt.plot(target_betas, np.abs(f_mis - f_exact) / np.abs(f_exact), 'r-')
    plt.yscale('log')
    plt.axhline(0, color='black', linestyle=':')
    plt.ylabel('rel error', fontsize=14)
    plt.xlabel(r'$\beta$')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(args.path, 'free_energy_relative_error.png'), dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Figures saved to {args.path}")
    
   
     
