from style import DATA, apply_style, layout, label, inset, finish
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ==========================================
# NeurIPS 样式（textwidth ≈ 5.5 in）—— 三张图统一
# ==========================================
apply_style()

# ------------------------------------------
# 1. L=16 PBC : AMIS + Exact + VaTD
# ------------------------------------------
amis_L16_path = str(DATA/'zero_field/L16_pbc/pbc_free_energy_results.txt')
d16 = np.loadtxt(amis_L16_path, skiprows=2)
beta_L16        = d16[:, 0]
f_amis_L16      = d16[:, 1]
f_exact_L16     = d16[:, 2]
logZ_amis_L16   = -beta_L16 * f_amis_L16       # log Z / N
logZ_exact_L16  = -beta_L16 * f_exact_L16

vatd_path = str(DATA/'zero_field/isinglnZ.npy')
with open(vatd_path, 'rb') as fv:
    vatd_beta = np.load(fv)
    _         = np.load(fv)          # 原文件自带的 Exact,统一改用 AMIS 侧的精确解
    vatd_lnZ  = np.load(fv)

# 相对误差(VaTD 的 beta 与 L=16 AMIS 的 beta 网格未必一致,用插值对齐)
exact_at_vatd  = np.interp(vatd_beta, beta_L16, logZ_exact_L16)
err_vatd_L16   = np.abs((exact_at_vatd - vatd_lnZ) / exact_at_vatd)
err_amis_L16   = np.abs((logZ_exact_L16 - logZ_amis_L16) / logZ_exact_L16)

# ------------------------------------------
# 2. L=64 OBC : AMIS + Exact (直接读 txt)
# ------------------------------------------
amis_L64_path = str(DATA/'zero_field/L64_observables_2/free_energy_results.txt')
d64 = np.loadtxt(amis_L64_path, skiprows=2)
beta_L64     = d64[:, 0]
f_amis_L64   = d64[:, 1]
f_exact_L64  = d64[:, 2]
err_amis_L64 = np.abs((f_exact_L64 - f_amis_L64) / f_exact_L64)   # 与 txt 第 4 列一致

# ==========================================
# Figure:  1 x 2 , NeurIPS full-width
# ==========================================
fig, (ax1, ax2) = layout('A')

# -------- Panel (a): L=16 log Z / N ---------
ax1.plot(beta_L16,  logZ_exact_L16, color='dimgrey',        ls='-',  lw=1.6, alpha=0.9,
         label='Exact', zorder=1)
ax1.plot(vatd_beta, vatd_lnZ,       color='mediumseagreen', ls='-.', lw=1.3,
         label='VaTD',  zorder=2)
ax1.plot(beta_L16,  logZ_amis_L16,  color='hotpink',        ls='--', lw=1.3,
         label='MH-AMIS',  zorder=3)

ax1.set_xlabel(r'$\beta$', labelpad=2)
ax1.set_ylabel(r'$\log\mathcal{Z}\,/\,N$', labelpad=2)
ax1.legend(loc='lower right', frameon=False)


# Inset (a) : Relative Error  —— 往右上角微调,避免与 VaTD 曲线重叠
axins1 = inset(ax1,[0.24,0.59,0.41,0.32])
axins1.semilogy(vatd_beta, err_vatd_L16, color='mediumseagreen', lw=1.0)
axins1.semilogy(beta_L16,  err_amis_L16, color='hotpink',        lw=1.0)
axins1.set_ylabel('Rel. Error', fontsize=7, labelpad=1)
axins1.tick_params(axis='both', which='major', labelsize=6, pad=1)
axins1.tick_params(axis='both', which='minor', labelsize=6)

# -------- Panel (b): L=64 f(beta) ----------
ax2.plot(beta_L64, f_exact_L64, color='black',    ls='--', lw=1.3,
         label='Exact', zorder=2)
ax2.plot(beta_L64, f_amis_L64,  color='tab:blue', ls='-',  lw=1.3, alpha=0.85,
         label='MH-AMIS',  zorder=3)

ax2.set_xlabel(r'$\beta$', labelpad=2)
ax2.set_ylabel(r'$f(\beta)$', labelpad=2)
ax2.legend(loc='upper right', frameon=False, bbox_to_anchor=(0.98, 0.96))


# Inset (b) : Relative Error
axins2 = inset(ax2,[0.46,0.18,0.50,0.40])
axins2.semilogy(beta_L64, err_amis_L64, color='red', lw=1.0)
axins2.set_ylabel('Rel. Error', fontsize=7, labelpad=1)
axins2.tick_params(axis='both', which='major', labelsize=6, pad=1)
axins2.set_yticks([1e-8, 1e-7, 1e-6])


for z,tag,color in [(axins1,'L16_PBC','hotpink'),(axins2,'L64_OBC','red')]:
    b=np.loadtxt(DATA/'zero_field/bootstrap'/f'bootstrap_{tag}.txt')
    z.fill_between(b[:,0],b[:,5],b[:,6],color=color,alpha=.23,lw=0)
    z.set_ylim(min(b[:,5].min(),min(line.get_ydata().min() for line in z.lines))*.7,max(b[:,6].max(),max(line.get_ydata().max() for line in z.lines))*1.4)
    z.set_xticks([.25,.5,.75,1.] if z is axins2 else [.5,1.])
label(ax1,'a');label(ax2,'b')
finish(fig,'fig1_free_energy')
