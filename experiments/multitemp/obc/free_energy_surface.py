import os
import torch
import numpy as np
import scipy
import networkx as nx
from tqdm import tqdm
import matplotlib.pyplot as plt
from args import args
from build_sample_pool import SamplePoolBuilder
from model_beta_embedding import BETAS

def logcosh(x):
    return np.abs(x) + np.log(1 + np.exp(-2.0 * np.abs(x))) - np.log(2.0)

def compute_angle(i, j, k):
    """return angle difference between (ij) and (jk) (or, in other words, k to j and j to i), giving the 2D coordinates of the points."""
    k2j = j - k
    j2i = i - j
    return (np.arctan2(k2j[1], k2j[0]) - np.arctan2(j2i[1], j2i[0]) + np.pi) % (2.0 * np.pi) - np.pi

def calculate_exact_lnZ(L, beta):
    G = nx.grid_2d_graph(L, L)
    pos = {(i, j): np.array([i, j]) for i, j in G.nodes()}
    m = G.number_of_edges()
    directed_edge_list = [(i, j) for (i, j) in G.edges()] + [(j, i) for (i, j) in G.edges()]
    directed_edge_dic = {edge: idx for idx, edge in enumerate(directed_edge_list)}
    B = scipy.sparse.lil_matrix((2 * m, 2 * m), dtype=np.complex128)  # the non-backtracking matrix of size 2m x 2m
    for i in G:
        for j in G.neighbors(i):
            for k in G.neighbors(j):
                if k != i:
                    B[directed_edge_dic[(i, j)], directed_edge_dic[(j, k)]] = np.exp(
                        1j / 2.0 * compute_angle(pos[i], pos[j], pos[k])
                    )
    D = scipy.sparse.lil_matrix((2 * m, 2 * m), dtype=np.complex128)
    for i, j in directed_edge_list:
        D[directed_edge_dic[(i, j)], directed_edge_dic[(i, j)]] = np.tanh(1.0 * beta)
    lnZ = G.number_of_nodes() * np.log(2.0)
    for i, j in G.edges():
        lnZ += logcosh(1.0 * beta)
    A = scipy.sparse.eye(2 * m, 2 * m, dtype=np.complex128) - B @ D
    A = scipy.sparse.csc_matrix(A)
    LU = scipy.sparse.linalg.splu(A)
    logdet = np.sum(np.log(LU.U.diagonal()))
    logdet = np.real(logdet)
    lnZ += 0.5 * logdet
    return lnZ

   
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
    for b in tqdm(target_betas):
        lnZ_exact = calculate_exact_lnZ(L, b)
        f_exact.append(-lnZ_exact / (L**2) / b)
    f_exact = np.array(f_exact)

    plt.figure(figsize=(10, 6))
    plt.plot(target_betas, f_exact, 'k--', label = 'Exact (Kac-Ward)', linewidth=2, alpha=0.7)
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
    
   
     





