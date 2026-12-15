"""Rendering and input-validation smoke check on genuine completed cold data."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from plot_mpvan_style_six_seeds import load_region, style
paths=[Path(f'runs/budget_v1/seeds6/replicate{r}/budget900000/results.csv') for r in range(3)]
data=load_region(paths,'cold')
fig,ax=plt.subplots(figsize=(5.6,4.2));style(ax,data,'cold')
assert ax.get_yscale()=='linear'
np.testing.assert_array_equal(ax.lines[0].get_ydata(),np.median(data['errors'],axis=1))
fig.canvas.draw()
plt.close(fig)
print('Cold input validation, pointwise median and linear-axis render passed.')
