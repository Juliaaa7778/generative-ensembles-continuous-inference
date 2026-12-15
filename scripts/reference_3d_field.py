"""Exact magnetization by differentiating the original layer contraction."""
from pathlib import Path
import json
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments/flash_van/ising3d/out/amis_L4_field2d.json'
if not SOURCE.exists(): SOURCE = ROOT / 'data/field3d/plane.json'

L = 4
n = L * L
ids = np.arange(1 << n, dtype=np.uint64)
spins = ((ids[:, None] >> np.arange(n, dtype=np.uint64)) & 1).astype(float) * 2 - 1
s1 = spins.sum(1)
idx = np.arange(n).reshape(L, L)
pairs = []
for axis in (0, 1):
    pairs.extend(zip(idx.ravel(), np.roll(idx, -1, axis=axis).ravel()))
s2 = sum(spins[:, i] * spins[:, j] for i, j in pairs)

def transfer(v, t):
    for i in range(n):
        x = v.reshape(-1, 2, 1 << i)
        v = np.stack((x[:, 0] + t*x[:, 1], t*x[:, 0] + x[:, 1]), axis=1).reshape(-1)
    return v

def exact(beta, field):
    log_a = beta*s2 + field*s1
    scale = log_a.max()
    a = np.exp(log_a-scale)
    v = a.copy()
    dv = s1*a
    offset = scale
    t = np.exp(-2*beta)
    for _ in range(L-1):
        v = transfer(v, t)
        dv = transfer(dv, t)
        dv = (dv+s1*v)*a
        v *= a
        normalizer = v.max()
        v /= normalizer
        dv /= normalizer
        offset += n*beta+scale+np.log(normalizer)
    return offset+np.log(v.sum()), dv.sum()/v.sum()/L**3

if __name__ == '__main__':
    start = time.monotonic()
    data = json.loads(SOURCE.read_text())
    beta = np.array(data['betas'])[[0, 6, 12, 18, 24]]
    rows = []
    # Match every stored partition function on the plotted slices.
    deviations = []
    for r in data['rows']:
        if np.any(np.isclose(r['beta'], beta)):
            logz, m = exact(r['beta'], r['B'])
            deviations.append(abs(-logz/(r['beta']*64)-r['f_exact']))
    assert max(deviations) < 1e-12
    for b in beta:
        for field in np.linspace(-.1, .1, 201):
            logz, m = exact(b, field)
            rows.append((b, field, logz, m))
        print(f'completed beta {b:g}', flush=True)
    arr = np.array(rows)
    np.testing.assert_allclose(arr[:, 3].reshape(5, 201),
                               -arr[:, 3].reshape(5, 201)[:, ::-1], atol=1e-13)
    # Check the analytic derivative against finite differences at two step sizes.
    derivative_errors = []
    for b, field in [(.15, .04), (.275, .01), (.4, .02)]:
        _, m = exact(b, field)
        for step in (1e-5, 1e-6):
            fd = (exact(b, field+step)[0]-exact(b, field-step)[0])/(2*step*64)
            derivative_errors.append(abs(fd-m))
    assert max(derivative_errors) < 1e-7
    out = ROOT / 'reproduction-runs/references'
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out/'ising3d_exact_magnetization.txt', arr,
               header='beta B logZ m_exact', fmt='%.16e')
    audit = {'betas': beta.tolist(), 'fields_per_beta': 201,
             'max_f_difference_from_original': max(deviations),
             'max_derivative_check_error': max(derivative_errors),
             'L': 4, 'boundary': 'periodic within layers, open between layers',
             'seconds': time.monotonic()-start}
    (out/'ising3d_reference_audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
