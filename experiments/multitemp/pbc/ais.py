from __future__ import division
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


# --- 1. Kauffman 精确解部分  ---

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


# --- 2. 高精度 AIS 部分 ---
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

# --- 3. 主程序：对比与绘图 ---
if __name__ == "__main__":
    L = 16
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    target_betas = np.linspace(0.1, 1.0, 50)  # 为了平滑，取50个点
    
    f_ais = []
    f_exact = []
    
    print(f"Starting calculation for L={L} on {device}...")
    
    for b in tqdm(target_betas, desc="Computing Beta path"):
        # 1. 计算 AIS (数值近似)
        # 这里使用 n_samp=10000, n_inter=1000 以获得极高精度
        lz_ais = run_ais(L, b, n_inter=1000, n_samp=10000, device=device)
        f_ais.append(-lz_ais / (b * L**2))
        
        # 2. 计算 Kauffman 精确解
        j = 1
        lz_exact = calculate_exact_lnZ(L, j, b)
        f_exact.append(-lz_exact / (b * L**2))

    f_ais = np.array(f_ais)
    f_exact = np.array(f_exact)
    rel_error = np.abs(f_ais - f_exact) / np.abs(f_exact)

    # --- 绘图 ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

    # 自由能对比图
    ax1.plot(target_betas, f_exact, 'k--', label='Exact (Kauffman)', linewidth=2)
    ax1.plot(target_betas, f_ais, 'r-', label='AIS Estimation', alpha=0.6)
    ax1.set_ylabel(r'Free Energy per site $f(\beta)$', fontsize=12)
    ax1.set_title(f'Comparison: AIS vs Exact Solution (L={L}, OBC)', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 相对误差图
    ax2.plot(target_betas, rel_error, 'b-o', markersize=4, label='Relative Error')
    ax2.set_yscale('log')
    ax2.set_xlabel(r'Inverse Temperature $\beta$', fontsize=12)
    ax2.set_ylabel('Relative Error', fontsize=12)
    ax2.axhline(1e-4, color='gray', linestyle=':', label='1e-4 Threshold')
    ax2.grid(True, which='both', linestyle='--', alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plt.savefig('ais.png', dpi=150, bbox_inches='tight')

    print(f"Mean Relative Error: {np.mean(rel_error):.2e}")