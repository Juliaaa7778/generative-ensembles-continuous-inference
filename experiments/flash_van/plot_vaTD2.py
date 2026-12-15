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
    _ = np.load(f1)          # 忽略该文件自带的 Exact，后续统一使用正确的基准线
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
# Exact 用粗实线+半透明打底，VaTD 用虚线，AMIS 用点线，错开视觉重叠
curve11 = ax1.plot(beta_amis, logZ_exact_amis, color='dimgrey', label='Exact', linestyle='-', linewidth=4, alpha=0.8, zorder=1)
curve13 = ax1.plot(beta_amis, logZ_amis, color='hotpink', label='AMIS', linestyle='--', linewidth=4, zorder=3)
curve12 = ax1.plot(vatc_betaLst, vatclnZ, color='mediumseagreen', label='VaTD', linestyle='-.', linewidth=4, zorder=2)


# 将原来的 title 改为 ylabel
ax1.set_ylabel(r'$\log\mathcal{Z}~ / ~N$', fontsize=26)
ax1.set_xlabel(r'$\beta$', fontsize=24)
ax1.tick_params(labelsize=24)
ax1.tick_params(axis='y')
ax1.legend(loc='lower right', fontsize=26)

# --- 子图：相对误差对比 ---
subax = add_subplot_axes(ax1, [0.15, 0.5, 0.4, 0.4])

# 统一使用正确的 Exact 计算误差（通过插值对齐 beta 维度以防两边数据点不完全一致）
exact_for_vatd = np.interp(vatc_betaLst, beta_amis, logZ_exact_amis)

# ==========================================
# 修改部分：计算相对误差 (Relative Error)
# ==========================================
error_vatd = np.abs((exact_for_vatd - vatclnZ) / exact_for_vatd)
error_amis = np.abs((logZ_exact_amis - logZ_amis) / logZ_exact_amis)

# 绘制两条误差线（颜色与主图对应）
curve21 = subax.semilogy(vatc_betaLst, error_vatd, color='mediumseagreen', label='VaTD', linestyle='-', linewidth=3)
curve22 = subax.semilogy(beta_amis, error_amis, color='hotpink', label='AMIS', linestyle='-', linewidth=3)

# ==========================================
# 修改部分：修改标题为 Rel. Error
# ==========================================
subax.set_title('Rel. Error', fontsize=23)
subax.tick_params(labelsize=22)
subax.set_xlabel(r'$\beta$', fontsize=24)

# 留出顶部空间并将图例移到右上角，防止遮挡曲线
# 注意：改为相对误差后，量级可能会发生变化，如果你发现顶部空间不够或者太大，
# 可以根据实际跑出来的数据量级调整下面的 ylim 值。
# subax.set_ylim(top=1e-2) 
# subax.legend(loc='upper right', fontsize=16) 

# --- 保存文件 ---
fig1.savefig('isinglnZ_comparison.pdf', bbox_inches='tight')
fig1.savefig('isinglnZ_comparison.png', dpi=600, bbox_inches='tight')
plt.close()