from pathlib import Path as _PortablePath  # repository-relative execution
import os
import torch
import numpy as np
import scipy.sparse.linalg
import networkx as nx
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from args import args
from build_sample_pool import SamplePoolBuilder
from model_beta_embedding import BETAS

# ... [保留你原有的 logcosh, compute_angle, calculate_exact_lnZ, ising_energy_obc, checkerboard_metropolis, run_ais, calculate_free_energy_surface 定义] ...

def logcosh(x):
    return np.abs(x) + np.log(1 + np.exp(-2.0 * np.abs(x))) - np.log(2.0)


def compute_angle(i, j, k):
    """return angle difference between (ij) and (jk) (or, in other words, k to j and j to i), 
    giving the 2D coordinates of the points."""
    k2j = j - k
    j2i = i - j
    return (np.arctan2(k2j[1], k2j[0]) - np.arctan2(j2i[1], j2i[0]) + np.pi) % (2.0 * np.pi) - np.pi


def calculate_exact_lnZ(L, beta):
    G = nx.grid_2d_graph(L, L)
    pos = {(i, j): np.array([i, j]) for i, j in G.nodes()}
    m = G.number_of_edges()
    directed_edge_list = [(i, j) for (i, j) in G.edges()] + [(j, i) for (i, j) in G.edges()]
    directed_edge_dic = {edge: idx for idx, edge in enumerate(directed_edge_list)}
    
    # 构建 B 矩阵 (Non-backtracking)
    B = scipy.sparse.lil_matrix((2 * m, 2 * m), dtype=np.complex128)
    for i in G:
        for j in G.neighbors(i):
            for k in G.neighbors(j):
                if k != i:
                    B[directed_edge_dic[(i, j)], directed_edge_dic[(j, k)]] = np.exp(
                        1j / 2.0 * compute_angle(pos[i], pos[j], pos[k])
                    )
    
    # 构建 D 矩阵 (Tanh weights)
    D = scipy.sparse.lil_matrix((2 * m, 2 * m), dtype=np.complex128)
    for i, j in directed_edge_list:
        D[directed_edge_dic[(i, j)], directed_edge_dic[(i, j)]] = np.tanh(beta)
        
    lnZ = G.number_of_nodes() * np.log(2.0)
    for i, j in G.edges():
        lnZ += logcosh(beta)
        
    A = scipy.sparse.eye(2 * m, 2 * m, dtype=np.complex128) - B @ D
    A = scipy.sparse.csc_matrix(A)
    
    # 计算行列式的 log
    LU = scipy.sparse.linalg.splu(A)
    logdet = np.sum(np.log(LU.U.diagonal()))
    lnZ += 0.5 * np.real(logdet)
    return lnZ


# ============= AIS 部分 =============
def ising_energy_obc(cfgs):
    L = cfgs.shape[1]
    energy = -torch.sum(cfgs[:, :, :L-1] * cfgs[:, :, 1:], dim=(1, 2))
    energy += -torch.sum(cfgs[:, :L-1, :] * cfgs[:, 1:, :], dim=(1, 2))
    return energy


def checkerboard_metropolis(cfgs, beta):
    L = cfgs.shape[1]
    device = cfgs.device
    coords = torch.stack(torch.meshgrid(torch.arange(L), torch.arange(L), indexing='ij')).to(device)
    mask_red = ((coords[0] + coords[1]) % 2 == 0)
    mask_black = ((coords[0] + coords[1]) % 2 == 1)

    for mask in [mask_red, mask_black]:
        neighbors = torch.zeros_like(cfgs)
        neighbors[:, :-1, :] += cfgs[:, 1:, :]
        neighbors[:, 1:, :] += cfgs[:, :-1, :]
        neighbors[:, :, :-1] += cfgs[:, :, 1:]
        neighbors[:, :, 1:] += cfgs[:, :, :-1]
        dE = 2 * cfgs * neighbors
        accept = (torch.rand(cfgs.shape, device=device) < torch.exp(-beta * dE)) & mask
        cfgs[accept] *= -1.0
    return cfgs


def run_ais(L, target_beta, n_inter=1000, n_samp=10000, device='cpu'):
    betas = torch.linspace(0, target_beta, n_inter, device=device)
    cfgs = (torch.randint(0, 2, (n_samp, L, L), device=device).float() * 2 - 1)
    log_w = torch.zeros(n_samp, device=device)
    logZ0 = (L * L) * np.log(2.0)
    
    for i in range(len(betas) - 1):
        b_curr, b_next = betas[i], betas[i+1]
        log_w += -(b_next - b_curr) * ising_energy_obc(cfgs)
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
    print("Calculating Exact Solution (Kac-Ward)...")
    f_exact = []
    for b in tqdm(target_betas, desc="Computing Exact"):
        lnZ_exact = calculate_exact_lnZ(L, b)
        f_exact.append(-lnZ_exact / (L**2) / b)
    f_exact = np.array(f_exact)

    # 计算相对误差
    rel_error_ais = np.abs(f_ais - f_exact) / np.abs(f_exact)
    rel_error_mis = np.abs(f_mis - f_exact) / np.abs(f_exact)

    
    # ============= 加载外部数据进行叠加 =============
    
    # 1. 加载 10 个点的 seed7 数据
    beta_list_10 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    f_exact_10 = np.loadtxt(str(_PortablePath(__file__).resolve().parents[3] / "experiments" / 'multitemp/output/L16_exact.txt'))[:10, 3]
    df_10 = pd.read_csv(str(_PortablePath(__file__).resolve().parents[3] / "experiments" / 'multitemp/output/all_beta_emb_epochs100k_seed7/vfe_multitemp.txt'), sep="\s+", header=None, comment='#')
    vfe_10 = df_10.iloc[:, 1].values
    rel_err_seed7_10 = calc_relative_error(f_exact_10, vfe_10)

    """
    # 2. 加载 100 个点的 seed7 数据
    beta_list_100 = np.linspace(0.01, 1.0, 100)
    f_exact_100 = np.loadtxt("reproduction-runs/multitemp/output/exact_L16_100.txt")[:100, 3]
    df_100 = pd.read_csv("reproduction-runs/multitemp/output/all_100temps_base_seed7/vfe_multitemp.txt", sep="\s+", header=None, comment='#')
    vfe_100 = df_100.iloc[:, 1].values
    rel_err_seed7_100 = calc_relative_error(f_exact_100, vfe_100)
    """

    # ============= 绘图 =============
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # 1. 自由能对比图 (上半部分保持原样)
    ax1.plot(target_betas, f_exact, 'k--', label='Exact (Kac-Ward)', linewidth=2.5, alpha=0.8)
    ax1.plot(target_betas, f_ais, 'r-', label='AIS', linewidth=2, alpha=0.7)
    ax1.plot(target_betas, f_mis, 'b-', label='MIS', linewidth=2, alpha=0.7)
    ax1.scatter(BETAS, f_training, color='orange', s=50, zorder=5, 
                label='Training Betas', alpha=0.8, edgecolors='darkred', linewidth=0.5)
    ax1.set_ylabel(r'Free Energy per site $f(\beta)$', fontsize=13)
    ax1.set_title(f'OBC: AIS vs MIS vs Training data (L={L})', fontsize=15, fontweight='bold')
    ax1.legend(fontsize=11, loc='best')
    ax1.grid(True, alpha=0.3)

    # 2. 相对误差图 (叠加新逻辑)
    # 原有：AIS (红色圆点), MIS (蓝色方块)
    ax2.plot(target_betas, rel_error_ais, 'r-o', markersize=4, label='AIS Relative Error', alpha=0.7)
    ax2.plot(target_betas, rel_error_mis, 'b-s', markersize=4, label='MIS Relative Error', alpha=0.7)
    
    # 新加 1: Seed7 (10 temps) - 深绿色线 + 菱形点
    ax2.plot(beta_list_10, rel_err_seed7_10, color='forestgreen', marker='d', linestyle='-', 
             markersize=4, label='Training Points', alpha=0.8)
    """
    # 新加 2: Seed7 (100 temps) - 暗金色线 + 圆形点 (针对 100 点，点会自动变密集)
    ax2.plot(beta_list_100, rel_err_seed7_100, color='darkgoldenrod', marker='o', linestyle='-', 
             markersize=3, label='Seed7 (100 temps)', alpha=0.7)
    """

    # 格式设置保持一致
    ax2.set_yscale('log')
    ax2.set_xlabel(r'Inverse Temperature $\beta$', fontsize=13)
    ax2.set_ylabel('Relative Error', fontsize=13)
    ax2.axhline(1e-4, color='gray', linestyle=':', linewidth=1.5, label='1e-4 Threshold')
    ax2.grid(True, which='both', linestyle='--', alpha=0.4)
    # 增加 legend 列数防止遮挡
    ax2.legend(fontsize=11, loc='best', ncol=2) 

    plt.tight_layout()
    plt.savefig(os.path.join(args.path, 'ais_mixture_comparison3.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # ============= 打印统计信息 (增加新项) =============
    print(f"\n{'='*60}")
    print(f"Results Summary for L={L}")
    print(f"{'='*60}")
    print(f"Mean Relative Error (AIS):      {np.mean(rel_error_ais):.2e}")
    print(f"Mean Relative Error (MIS):      {np.mean(rel_error_mis):.2e}")
    print(f"Mean Relative Error (Training Points): {np.mean(rel_err_seed7_10):.2e}")
    
    # print(f"Mean Relative Error (Seed7-100):{np.mean(rel_err_seed7_100):.2e}")
    print(f"{'='*60}")
    print(f"Figure saved to {os.path.join(args.path, 'ais_mixture_comparison3.png')}")
