import numpy as np
import matplotlib.pyplot as plt
import os
import torch
from tqdm import tqdm
from math import fsum
from numpy import arccosh, arctanh, cos, cosh, exp, log, pi, sinh, sqrt
from scipy.special import logsumexp

# ── 导入你项目里的模块（脚本需和原项目放在同一文件夹）──────────────────────────
from args import args
from build_sample_pool_pbc import SamplePoolBuilder

# ════════════════════════════════════════════════════════════════
# 1. 精确解 lnZ（Kaufman / Kac-Ward）
# ════════════════════════════════════════════════════════════════
def h(j, beta):      return beta * j
def h_star(j, beta): return arctanh(exp(-2 * beta * j))

def gamma(n, j, beta, r):
    return arccosh(
        cosh(2 * h_star(j, beta)) * cosh(2 * h(j, beta)) -
        sinh(2 * h_star(j, beta)) * sinh(2 * h(j, beta)) * cos(r * pi / n))

def calculate_exact_lnZ(n, j, beta):
    beta_c = 0.5 * log(1 + sqrt(2))
    s = 1 if beta > beta_c else -1
    z_even_cosh = fsum([log(2 * cosh(n / 2 * gamma(n, j, beta, 2 * r))) for r in range(n)])
    z_even_sinh = fsum([log(2 * sinh(n / 2 * gamma(n, j, beta, 2 * r))) for r in range(n)])
    z_odd_cosh  = fsum([log(2 * cosh(n / 2 * gamma(n, j, beta, 2 * r + 1))) for r in range(n)])
    z_odd_sinh  = fsum([log(2 * sinh(n / 2 * gamma(n, j, beta, 2 * r + 1))) for r in range(n)])
    log_sum_part = logsumexp([z_odd_cosh, z_odd_sinh, z_even_cosh, z_even_sinh], b=[1, 1, 1, s])
    return -log(2) + 0.5 * n**2 * log(2 * sinh(2 * h(j, beta))) + log_sum_part

# ════════════════════════════════════════════════════════════════
# 2. MIS 自由能估计
# ════════════════════════════════════════════════════════════════
def calculate_free_energy_surface(pool, target_betas, L, device):
    energies    = torch.from_numpy(pool['energies']).to(device)
    log_p_matrix = torch.from_numpy(pool['log_probs_matrix']).to(device)
    K = log_p_matrix.shape[1]
    N_total = energies.shape[0]
    log_nk_n = -np.log(K)
    log_q_mix = torch.logsumexp(log_p_matrix + log_nk_n, dim=1)
    free_energies = []
    for beta_t in target_betas:
        log_w = -beta_t * energies - log_q_mix
        log_z_hat = torch.logsumexp(log_w, dim=0) - np.log(N_total)
        f_beta = -(1.0 / (beta_t * L**2)) * log_z_hat
        free_energies.append(f_beta.item())
    return np.array(free_energies)

# ════════════════════════════════════════════════════════════════
# 3. 加载 VaTD 数据（isinglnZ.npy 需与本脚本在同一目录）
# ════════════════════════════════════════════════════════════════
script_dir = os.path.dirname(os.path.abspath(__file__))
npy_path   = os.path.join(script_dir, 'isinglnZ.npy')

with open(npy_path, 'rb') as f:
    vatc_betaLst = np.load(f)
    extlnZ       = np.load(f)
    vatclnZ      = np.load(f)

# VaTD 相对误差（|exact - approx| / |exact|）
vatd_rel_error = np.abs(extlnZ - vatclnZ) / np.abs(extlnZ)

# ════════════════════════════════════════════════════════════════
# 4. 计算 MIS 相对误差
# ════════════════════════════════════════════════════════════════
L = args.L
BETAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
torch.manual_seed(args.seed)

pool_path = os.path.join(args
                         .path, "sample_pool.npz")
builder   = SamplePoolBuilder(args)

if args.load_pool:
    sample_pool = builder.load_sample_pool(pool_path)
else:
    sample_pool = builder.build_sample_pool(BETAS, samples_per_beta=10000)
    builder.save_sample_pool(sample_pool, pool_path)

target_betas = np.linspace(0.1, 1.0, 50)

print("Computing MIS free energy ...")
f_mis = calculate_free_energy_surface(sample_pool, target_betas, L, args.device)

print("Computing exact free energy ...")
f_exact = np.array([-calculate_exact_lnZ(L, 1, b) / (L**2 * b) for b in tqdm(target_betas)])

mis_rel_error = np.abs(f_mis - f_exact) / np.abs(f_exact)

# ════════════════════════════════════════════════════════════════
# 5. 合并绘图
# ════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 6))

ax.semilogy(vatc_betaLst,  vatd_rel_error,
            color='hotpink', linewidth=2.5, linestyle='-',
            label='VaTD  (relative error)')

ax.semilogy(target_betas,  mis_rel_error,
            color='steelblue', linewidth=2.5, linestyle='-',
            label='MIS  (relative error)')

ax.set_xlabel(r'$\beta$', fontsize=16)
ax.set_ylabel('Relative Error', fontsize=16)
ax.set_title('Relative Error Comparison: VaTD vs MIS', fontsize=17)
ax.tick_params(labelsize=14)
ax.legend(fontsize=14)
ax.grid(True, which='both', linestyle='--', alpha=0.4)

fig.tight_layout()
out_path = os.path.join(args.path, 'combined_relative_error.png')
fig.savefig(out_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Figure saved → {out_path}")