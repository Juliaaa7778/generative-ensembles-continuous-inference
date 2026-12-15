import os
import torch
import numpy as np
import scipy
import scipy.sparse.linalg
import networkx as nx
from tqdm import tqdm
import matplotlib.pyplot as plt
import time

# --- 1. Kac-Ward 精确解部分 (提取自你的代码) ---
def logcosh(x):
    return np.abs(x) + np.log(1 + np.exp(-2.0 * np.abs(x))) - np.log(2.0)

def compute_angle(i, j, k):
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

# --- 2. 高精度 AIS 部分 ---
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
        
        # 2. 计算 Kac-Ward (精确解)
        lz_exact = calculate_exact_lnZ(L, b)
        f_exact.append(-lz_exact / (b * L**2))

    f_ais = np.array(f_ais)
    f_exact = np.array(f_exact)
    rel_error = np.abs(f_ais - f_exact) / np.abs(f_exact)

    # --- 绘图 ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

    # 自由能对比图
    ax1.plot(target_betas, f_exact, 'k--', label='Exact (Kac-Ward)', linewidth=2)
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