from pathlib import Path as _PortablePath  # repository-relative execution
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. 读取 AMIS 数据
# ==========================================
amis_data_path = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'ising2d_original/out/L16_pbc_observables/pbc_free_energy_results.txt')
data = np.loadtxt(amis_data_path, skiprows=2)
beta_amis = data[:, 0]
f_adaptive = data[:, 1]
f_exact = data[:, 2]

# 计算 log Z / N
logZ_amis = -beta_amis * f_adaptive
logZ_exact_amis = -beta_amis * f_exact

# ==========================================
# 2. 读取 VaTD 数据 
# ==========================================
vatd_data_path = str(_PortablePath(__file__).resolve().parents[2] / "experiments" / 'flash_van/out/isinglnZ.npy')
with open(vatd_data_path, 'rb') as f1:
    vatc_betaLst = np.load(f1)
    extlnZ = np.load(f1)     # 保留他们的 Exact，专门用来算他们自己的误差
    vatclnZ = np.load(f1)

# ==========================================
# 3. 开始绘图
# ==========================================
fig1, ax1 = plt.subplots(figsize=[10,9])

def add_subplot_axes(ax,rect,facecolor='w'):
    fig = plt.gcf()
    box = ax.get_position()
    width = box.width
    height = box.height
    inax_position  = ax.transAxes.transform(rect[0:2])
    transFigure = fig.transFigure.inverted()
    infig_position = transFigure.transform(inax_position)
    x = infig_position[0]
    y = infig_position[1]
    width *= rect[2]
    height *= rect[3]
    subax = fig.add_axes([x,y,width,height],facecolor=facecolor)
    x_labelsize = subax.get_xticklabels()[0].get_size()
    y_labelsize = subax.get_yticklabels()[0].get_size()
    x_labelsize *= rect[2]**0.5
    y_labelsize *= rect[3]**0.5
    subax.xaxis.set_tick_params(labelsize=x_labelsize)
    subax.yaxis.set_tick_params(labelsize=y_labelsize)
    return subax

# --- 主图：Exact, VaTD, AMIS ---
curve11 = ax1.plot(beta_amis, logZ_exact_amis, color='dimgrey', label='Exact', linestyle='--', linewidth=4)
curve12 = ax1.plot(vatc_betaLst, vatclnZ, color='hotpink', label='VaTD', linestyle='-', linewidth=4)
curve13 = ax1.plot(beta_amis, logZ_amis, color='mediumseagreen', label='AMIS', linestyle='-.', linewidth=4)

ax1.set_title(r'$\log\mathcal{Z}~ / ~N$', fontsize=26)
ax1.set_xlabel(r'$\beta$', fontsize=24)
ax1.tick_params(labelsize=24)
ax1.tick_params(axis='y')
ax1.legend(loc='lower right', fontsize=26)

# --- 子图：绝对误差对比 ---
subax = add_subplot_axes(ax1, [0.15, 0.5, 0.4, 0.4])

# 1. VaTD 的绝对误差
error_vatd = np.abs(extlnZ - vatclnZ)

# 2. AMIS 的绝对误差
error_amis = np.abs(logZ_exact_amis - logZ_amis)

# 绘制两条误差线
curve21 = subax.semilogy(vatc_betaLst, error_vatd, color='hotpink', label='VaTD', linestyle='-')
curve22 = subax.semilogy(beta_amis, error_amis, color='mediumseagreen', label='AMIS', linestyle='-.')

subax.set_title('Absolute Error', fontsize=23)
subax.tick_params(labelsize=22)
subax.set_xlabel(r'$\beta$', fontsize=24)
subax.legend(loc='best', fontsize=16) 

# --- 保存文件 ---
fig1.savefig('isinglnZ_comparison.pdf', bbox_inches='tight')
fig1.savefig('isinglnZ_comparison.png', dpi=600, bbox_inches='tight')
plt.close()