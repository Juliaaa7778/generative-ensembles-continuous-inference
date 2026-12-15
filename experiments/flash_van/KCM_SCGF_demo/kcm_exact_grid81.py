from pathlib import Path
import multiprocessing as mp
import numpy as np
from kcm_model import KCM1D
from kcm_large import exact_scgf_finite_time

KCM = None


def point(item):
    i, s = item
    return i, exact_scgf_finite_time(KCM, s, 20.)


if __name__ == '__main__':
    KCM = KCM1D(L=16, model='FA', c=.5)
    grid = np.linspace(-1., 1.5, 81)
    values = np.empty(len(grid))
    with mp.get_context('fork').Pool(4) as pool:
        for count, (i, value) in enumerate(pool.imap_unordered(point, enumerate(grid))):
            values[i] = value
            if (count + 1) % 10 == 0:
                print(f'exact reference {count+1}/81', flush=True)
    root = Path(__file__).resolve().parent
    original = np.loadtxt(root/'results_neural_L16/scgf_neural_FA_L16_c0.5_t20.0.txt')
    np.testing.assert_allclose(values[::2], original[:,1], atol=6e-9, rtol=1e-10)
    out = root/'results_neural_denser_20261011/forward_kl/joint_revision'
    out.mkdir(exist_ok=True)
    np.savez(out/'exact_grid81.npz', s=grid, theta=values)
    print('EXACT_REFERENCE_COMPLETE', flush=True)
