from __future__ import division
from pathlib import Path as _PortablePath  # repository-relative execution
import os
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from math import fsum
# 显式引入 numpy 的数学函数，覆盖 math 中的同名函数，支持数组操作
from numpy import (
    arccosh, arctanh, cos, cosh, exp, log, pi, sinh, sqrt
)
from scipy.special import logsumexp
import pandas as pd

from args import args
from model_pbc_1row_sliding import BETAS
from build_sample_pool_pbc import SamplePoolBuilder

# ============= Kauffman 精确解部分 (Finite Size PBC) =============
def h(j, beta):
    return beta * j

def h_star(j, beta):
    return arctanh(exp(-2 * beta * j))

def gamma(n, j, beta, r):
    # 注意：这里使用 numpy 的函数以支持向量化或保持一致性
    val = cosh(2 * h_star(j, beta)) * cosh(2 * h(j, beta)) - \
          sinh(2 * h_star(j, beta)) * sinh(2 * h(j, beta)) * cos(r * pi / n)
    return arccosh(val)

def calculate_exact_lnZ(n, j, beta):
    """
    Kauffman Exact Solution for finite 2D Ising model with PBC.
    """
    # 临界 beta 值 (约 0.44068)
    beta_c = 0.5 * log(1 + sqrt(2))
    
    # 符号判定: T > Tc (beta < beta_c) -> s = -1; T < Tc -> s = 1
    s = 1 if beta > beta_c else -1
    
    # 计算四个扇区的贡献
    # range(n) 生成 0 到 n-1
    z_even_cosh = fsum([log(2 * cosh(n / 2 * gamma(n, j, beta, 2 * r))) for r in range(n)])
    z_even_sinh = fsum([log(2 * sinh(n / 2 * gamma(n, j, beta, 2 * r))) for r in range(n)])
    z_odd_cosh  = fsum([log(2 * cosh(n / 2 * gamma(n, j, beta, 2 * r + 1))) for r in range(n)])
    z_odd_sinh  = fsum([log(2 * sinh(n / 2 * gamma(n, j, beta, 2 * r + 1))) for r in range(n)])

    # Z = 1/2 * (2*sinh(2h))^(n^2/2) * (Z_odd_cosh + Z_odd_sinh + Z_even_cosh + s * Z_even_sinh)
    # 取对数: -ln2 + n^2/2 * ln(...) + LogSumExp(...)
    
    log_sum_part = logsumexp(
        [z_odd_cosh, z_odd_sinh, z_even_cosh, z_even_sinh],
        b=[1, 1, 1, s]
    )

    return -log(2) + 0.5 * (n**2) * log(2 * sinh(2 * h(j, beta))) + log_sum_part

def compute_free_energy_is(pool, log_q_mix, target_beta):
    """
    Compute free energy using Mixture Importance Sampling (Standard IS).
    """
    energies = pool['energies']
    configs = pool['configs']
    N_total = len(energies)
    
    # 1. 计算 Log Weights
    log_weights = -target_beta * energies - log_q_mix
    
    # 2. 计算 Free Energy
    # ln Z = LogSumExp(log_weights) - ln(N)
    log_z = logsumexp(log_weights) - np.log(N_total)
    
    # 3. ESS (Effective Sample Size)
    log_sum_w = logsumexp(log_weights)
    log_sum_w2 = logsumexp(2 * log_weights)
    log_ess = 2 * log_sum_w - log_sum_w2
    ess = np.exp(log_ess)
    
    L = configs.shape[1]
    volume = L * L
    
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

def calc_relative_error(x, y):
    # 防止除以0，虽然在自由能场景下不太可能为0
    return np.abs(x - y) / (np.abs(x) + 1e-10)

def main():
    L = args.L
    if not os.path.exists(args.path):
        os.makedirs(args.path)
        
    builder = SamplePoolBuilder(args)
    pool_path = os.path.join(args.path, "sample_pool.npz")
    
    # 1. 加载 Sample Pool
    if args.load_pool and os.path.exists(pool_path):
        print("Loading sample pool...")
        pool = builder.load_sample_pool(pool_path)
    else:
        print("Building new sample pool...")
        pool = builder.build_sample_pool(BETAS, samples_per_beta=10000)
        builder.save_sample_pool(pool, pool_path)
    
    if 'log_probs_matrix' not in pool:
        raise ValueError("Pool missing 'log_probs_matrix'. Please rebuild.")

    # 2. 准备 Q(x)
    print("Calculating mixture proposal probabilities...")
    log_probs_matrix = pool['log_probs_matrix'] 
    K = log_probs_matrix.shape[1]
    log_q_mix = logsumexp(log_probs_matrix, axis=1) - np.log(K)
    
    # 3. 计算目标曲线 (46个点)
    target_betas = np.linspace(0.1, 1.0, 46)
    print(f"Computing free energy for {len(target_betas)} points using Importance Sampling...")
    
    results = []
    for b in tqdm(target_betas, desc="Computing AIS"):
        results.append(compute_free_energy_is(pool, log_q_mix, b))

    # 提取曲线数据
    betas_plot = np.array([r['beta'] for r in results])
    f_ais = np.array([r['free_energy'] for r in results])
    
    # 4. 【修正】计算训练点 (Training Betas) 的自由能
    # 不能直接用循环剩下的 b，必须重新遍历 BETAS 列表
    print("Computing free energy at Training Betas...")
    f_training_vals = []
    for b_train in BETAS:
        res = compute_free_energy_is(pool, log_q_mix, b_train)
        f_training_vals.append(res['free_energy'])
    f_training_vals = np.array(f_training_vals)

    # 5. 计算精确解
    print("Calculating Exact Solution (Kauffman)...")
    f_exact = []
    j_coupling = 1.0
    for b in tqdm(target_betas, desc="Computing Exact"):
        lnZ_exact = calculate_exact_lnZ(L, j_coupling, b)
        f_exact.append(-lnZ_exact / (L**2) / b)
    f_exact = np.array(f_exact)

    # 6. 计算相对误差
    rel_error = calc_relative_error(f_exact, f_ais)

    # ============= 加载外部数据进行叠加 (带保护) =============
    external_data_loaded = False
    try:
        # 你的路径
        path_exact_txt = str(_PortablePath(__file__).resolve().parents[3] / "experiments" / 'multitemp/output/pbc_ising_kaufman.txt')
        path_vfe_txt = str(_PortablePath(__file__).resolve().parents[3] / "experiments" / 'multitemp/output/pbc_1row_sliding/vfe_multitemp.txt')
        
        if os.path.exists(path_exact_txt) and os.path.exists(path_vfe_txt):
            # 1. 加载 Exact
            # 假设文件第一列是 beta, 第二列是 f_exact
            # 这里你用了 [:10]，确保数据长度够用
            f_exact_10 = np.loadtxt(path_exact_txt)[:10, 1]
            
            # 2. 加载 VFE
            df_10 = pd.read_csv(path_vfe_txt, sep="\s+", header=None, comment='#')
            vfe_10 = df_10.iloc[:10, 1].values # 同样限制取前10个，防止长度不匹配
            
            beta_list_10 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            
            if len(f_exact_10) == 10 and len(vfe_10) == 10:
                rel_err_seed7_10 = calc_relative_error(f_exact_10, vfe_10)
                external_data_loaded = True
            else:
                print("Warning: External data length mismatch. Skipping external plot.")
        else:
            print("Warning: External data files not found. Skipping external plot.")
            
    except Exception as e:
        print(f"Error loading external data: {e}")

    
    # ==========================================
    # 绘图
    # ==========================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    
    # 图1: 自由能对比
    ax1.plot(target_betas, f_exact, 'k--', label='Exact (Kauffman)', linewidth=2.5, alpha=0.8)
    ax1.plot(target_betas, f_ais, 'r-', label='Pool', linewidth=2, alpha=0.7)
    
    # 画训练点：使用修正后的 f_training_vals
    ax1.scatter(BETAS, f_training_vals, color='orange', s=60, zorder=5, 
                label='Training Betas', alpha=0.9, edgecolors='darkred', linewidth=1.0)
    
    ax1.set_ylabel(r'Free Energy per site $f(\beta)$', fontsize=14)
    ax1.set_title(f'PBC Ising Model (L={L}) - Free Energy Calculation', fontsize=16, fontweight='bold')
    ax1.legend(fontsize=12, loc='best')
    ax1.grid(True, alpha=0.3)
    
    # 图2: 相对误差
    ax2.plot(target_betas, rel_error, 'r-o', markersize=4, label='Pool IS Relative Error', alpha=0.7)
    
    if external_data_loaded:
        ax2.plot(beta_list_10, rel_err_seed7_10, color='forestgreen', marker='d', linestyle='-', 
                 markersize=5, label='Baseline (Seed7)', alpha=0.8)

    ax2.set_yscale('log')
    ax2.set_xlabel(r'Inverse Temperature $\beta$', fontsize=14)
    ax2.set_ylabel('Relative Error', fontsize=14)
    
    # 参考线
    ax2.axhline(1e-4, color='gray', linestyle=':', linewidth=1.5, label='1e-4 Threshold')
    ax2.axhline(1e-5, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)
    
    ax2.grid(True, which='both', linestyle='--', alpha=0.4)
    ax2.legend(fontsize=12, loc='best', ncol=2) 

    plt.tight_layout()
    output_img = os.path.join(args.path, 'free_energy_error_comparison.png')
    plt.savefig(output_img, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Done. Plot saved to {output_img}")

if __name__ == "__main__":
    main()