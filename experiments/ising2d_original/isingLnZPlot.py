import numpy as np
import matplotlib.pyplot as plt


with open('./isinglnZ.npy', 'rb') as f1:
    vatc_betaLst = np.load(f1)
    extlnZ = np.load(f1)
    vatclnZ = np.load(f1)

fig1, ax1=plt.subplots(figsize=[10,9])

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

curve11 = ax1.plot(vatc_betaLst, extlnZ, color='dimgrey', label='Exact', linestyle='--', linewidth=4)
curve12 = ax1.plot(vatc_betaLst, vatclnZ, color='hotpink', label='VaTD',linestyle='-', linewidth=4)
ax1.set_title('$\log\mathcal{Z}~ / ~N$', fontsize=26)
ax1.set_xlabel(r'$\beta$', fontsize=24)
ax1.tick_params(labelsize=24)
ax1.tick_params(axis='y')
ax1.legend(loc='lower right', fontsize=26)

subax = add_subplot_axes(ax1, [0.15, 0.5, 0.4, 0.4])

error = np.abs(extlnZ - vatclnZ)
curve21 = subax.semilogy(vatc_betaLst, error, color='blue', label='Error', linestyle='-')
subax.set_title('Relative Error', fontsize=23)
subax.tick_params(labelsize=22)
subax.yaxis.set_ticks([3e-3, 4e-3, 5e-3, 6e-3])
subax.yaxis.set_ticklabels([r'$3\text{e}-3$', r'$4\text{e}-3$', r'$5\text{e}-3$', r'$6 \text{e}-3$'])
subax.set_xlabel(r'$\beta$', fontsize=24)

fig1.savefig('isinglnZ.pdf')
plt.close()
