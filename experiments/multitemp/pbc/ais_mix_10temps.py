from __future__ import division
from pathlib import Path as _PortablePath  # repository-relative execution
import os
from args import args
from model_pbc_1row_sliding import BETAS
from build_sample_pool_pbc import SamplePoolBuilder
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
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
import pandas as pd

# ============= Kauffman 精确解部分 =============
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

# ============= AIS 部分 =============
def ising_energy_pbc(cfgs):
    L = cfgs.shape[1]
    energy = -torch.sum(cfgs[:, :, :L-1] * cfgs[:, :, 1:], dim=(1, 2))
    energy += -torch.sum(cfgs[:, :L-1, :] * cfgs[:, 1:, :], dim=(1, 2))
    energy += -torch.sum(cfgs[:, :, 0] * cfgs[:, :, L - 1], dim=1)  # Horizontal wrap
    energy += -torch.sum(cfgs[:, 0, :] * cfgs[:, L - 1, :], dim=1)  # Vertical wrap

    return energy

def checkerboard_metropolis(cfgs, beta):
    L = cfgs.shape[1]
    device = cfgs.device
    
    # 建立棋盘格掩码 (可以预先生成以提高效率)
    indices = torch.arange(L, device=device)
    i, j = torch.meshgrid(indices, indices, indexing='ij')
    mask_red = ((i + j) % 2 == 0)
    mask_black = ~mask_red

    # 计算能量改变量 dE = 2 * s_i * sum(s_neighbors)
    # 使用 roll 实现周期边界：dims=(1, 2) 分别对应 H 和 W 轴
    for mask in [mask_red, mask_black]:
        neighbors = (
            torch.roll(cfgs, shifts=1, dims=1) +   # 上
            torch.roll(cfgs, shifts=-1, dims=1) +  # 下
            torch.roll(cfgs, shifts=1, dims=2) +   # 左
            torch.roll(cfgs, shifts=-1, dims=2)    # 右
        )
        
        dE = 2 * cfgs * neighbors
        # Metropolis 准则：exp(-beta * dE)
        # 注意：这里的 mask 确保我们只更新一半的格点，避免违反细致平衡
        prob = torch.exp(-beta * dE)
        accept = (torch.rand(cfgs.shape, device=device) < prob) & mask
        cfgs[accept] *= -1.0
        
    return cfgs

def run_ais(L, target_beta, n_inter=1000, n_samp=10000, device='cpu'):
    betas = torch.linspace(0, target_beta, n_inter, device=device)
    cfgs = (torch.randint(0, 2, (n_samp, L, L), device=device).float() * 2 - 1)
    log_w = torch.zeros(n_samp, device=device)
    logZ0 = (L * L) * np.log(2.0)
    
    for i in range(len(betas) - 1):
        b_curr, b_next = betas[i], betas[i+1]
        log_w += -(b_next - b_curr) * ising_energy_pbc(cfgs)
        cfgs = checkerboard_metropolis(cfgs, b_next)
        
    max_lw = torch.max(log_w)
    logZ_est = torch.log(torch.mean(torch.exp(log_w - max_lw))) + max_lw + logZ0
    return logZ_est.item()


# ============= MIS 部分 =============
def calculate_free_energy_surface(pool, target_betas, L, device):
    energies = torch.from_numpy(pool['energies']).to(device)
    log_p_matrix = torch.from_numpy(pool['log_probs_matrix']).to(device)
    K = log_p_matrix.shape[1]
    N_total = energies.shape[0]

    log_nk_n = -np.log(K)  # assuming uniform sampling across K temperatures
    log_q_mix = torch.logsumexp(log_p_matrix + log_nk_n, dim=1)  # shape (N_total,)
    free_energies = []

    for beta_t in target_betas:
        log_w = -beta_t * energies - log_q_mix  
        log_z_hat = torch.logsumexp(log_w, dim=0) - np.log(N_total)
        f_beta = -(1.0 / (beta_t * L**2)) * log_z_hat
        free_energies.append(f_beta.item())
    return np.array(free_energies)


def calc_relative_error(x, y):
    return np.abs(x - y) / np.abs(x)

if __name__ == "__main__":
    L = args.L
    device = args.device
    
    torch.manual_seed(args.seed)
    pool_path = os.path.join(args.path, "sample_pool.npz")
    builder = SamplePoolBuilder(args)

    # 加载或构建样本池 (MIS)
    if args.load_pool:
        sample_pool = builder.load_sample_pool(pool_path)
    else:
        sample_pool = builder.build_sample_pool(BETAS, samples_per_beta=10000)
        builder.save_sample_pool(sample_pool, pool_path)

    target_betas = np.linspace(0.1, 1.0, 46)  # 为了平滑，取50个点
    
    print(f"Starting calculation for L={L} on {device}...")
    
    # 1. 计算 MIS
    print("Calculating MIS free energy surface...")
    f_mis = calculate_free_energy_surface(sample_pool, target_betas, L, device)
    f_training = calculate_free_energy_surface(sample_pool, BETAS, L, device)
    
    # 2. 计算 AIS
    print("Calculating AIS free energy surface...")
    f_ais = []
    for b in tqdm(target_betas, desc="Computing AIS"):
        lz_ais = run_ais(L, b, n_inter=1000, n_samp=10000, device=device)
        f_ais.append(-lz_ais / (b * L**2))
    f_ais = np.array(f_ais)
    
    # 3. 计算精确解
    print("Calculating Exact Solution (Kauffman)...")
    f_exact = []
    j = 1
    for b in tqdm(target_betas, desc="Computing Exact"):
        lnZ_exact = calculate_exact_lnZ(L, j, b)
        f_exact.append(-lnZ_exact / (L**2) / b)
    f_exact = np.array(f_exact)

    # 计算相对误差
    rel_error_ais = np.abs(f_ais - f_exact) / np.abs(f_exact)
    rel_error_mis = np.abs(f_mis - f_exact) / np.abs(f_exact)

    
    # ============= 加载外部数据进行叠加 =============
    
    # 1. 加载 10 个点的 seed7 数据
    beta_list_10 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    f_exact_10 = np.loadtxt(str(_PortablePath(__file__).resolve().parents[3] / "experiments" / 'multitemp/output/pbc_ising_kaufman.txt'))[:10, 1]
    df_10 = pd.read_csv(str(_PortablePath(__file__).resolve().parents[3] / "experiments" / 'multitemp/output/pbc_1row_sliding/vfe_multitemp.txt'), sep="\s+", header=None, comment='#')
    vfe_10 = df_10.iloc[:, 1].values
    rel_err_seed7_10 = calc_relative_error(f_exact_10, vfe_10)


    # ============= 绘图 =============
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # 1. 自由能对比图 (上半部分保持原样)
    ax1.plot(target_betas, f_exact, 'k--', label='Exact (Kauffman)', linewidth=2.5, alpha=0.8)
    ax1.plot(target_betas, f_ais, 'r-', label='AIS', linewidth=2, alpha=0.7)
    ax1.plot(target_betas, f_mis, 'b-', label='MIS', linewidth=2, alpha=0.7)
    ax1.scatter(BETAS, f_training, color='orange', s=50, zorder=5, 
                label='Training Betas', alpha=0.8, edgecolors='darkred', linewidth=0.5)
    ax1.set_ylabel(r'Free Energy per site $f(\beta)$', fontsize=13)
    ax1.set_title(f'PBC: AIS vs MIS vs Training data (L={L})', fontsize=15, fontweight='bold')
    ax1.legend(fontsize=11, loc='best')
    ax1.grid(True, alpha=0.3)

    # 2. 相对误差图 (叠加新逻辑)
    # 原有：AIS (红色圆点), MIS (蓝色方块)
    ax2.plot(target_betas, rel_error_ais, 'r-o', markersize=4, label='AIS Relative Error', alpha=0.7)
    ax2.plot(target_betas, rel_error_mis, 'b-s', markersize=4, label='MIS Relative Error', alpha=0.7)
    
    # 新加 1: Seed7 (10 temps) - 深绿色线 + 菱形点
    ax2.plot(beta_list_10, rel_err_seed7_10, color='forestgreen', marker='d', linestyle='-', 
             markersize=4, label='Training (10 temps)', alpha=0.8)

    # 格式设置保持一致
    ax2.set_yscale('log')
    ax2.set_xlabel(r'Inverse Temperature $\beta$', fontsize=13)
    ax2.set_ylabel('Relative Error', fontsize=13)
    ax2.axhline(1e-4, color='gray', linestyle=':', linewidth=1.5, label='1e-4 Threshold')
    ax2.grid(True, which='both', linestyle='--', alpha=0.4)
    # 增加 legend 列数防止遮挡
    ax2.legend(fontsize=11, loc='best', ncol=2) 

    plt.tight_layout()
    plt.savefig(os.path.join(args.path, 'ais_mixture_comparison_10temps.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # ============= 打印统计信息 (增加新项) =============
    print(f"\n{'='*60}")
    print(f"Results Summary for L={L}")
    print(f"{'='*60}")
    print(f"Mean Relative Error (AIS):      {np.mean(rel_error_ais):.2e}")
    print(f"Mean Relative Error (MIS):      {np.mean(rel_error_mis):.2e}")
    print(f"Mean Relative Error (Training data): {np.mean(rel_err_seed7_10):.2e}")
    print(f"{'='*60}")
    print(f"Figure saved to {os.path.join(args.path, 'ais_mixture_comparison_10temps.png')}")