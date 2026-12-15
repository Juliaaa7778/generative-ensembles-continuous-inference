"""Wishart planted ensemble, Hamze et al. PRE 101, 052102 (2020)."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.special import logsumexp
from scipy.integrate import cumulative_trapezoid


def bits_from_ids(ids, n):
    return ((np.asarray(ids, dtype=np.uint64)[:, None] >> np.arange(n, dtype=np.uint64)) & 1).astype(np.int8)


@dataclass
class WPE:
    W: np.ndarray
    planted: np.ndarray
    seed: int

    def __post_init__(self):
        self.W = np.asarray(self.W, dtype=np.float64)
        self.planted = np.asarray(self.planted, dtype=np.int8)
        if self.W.ndim != 2 or len(self.planted) != self.W.shape[0]:
            raise ValueError('W and planted dimensions differ')
        if not np.all(np.isin(self.planted, [-1, 1])):
            raise ValueError('planted spins must be -1/+1')
        if not np.all(np.isfinite(self.W)) or np.max(np.abs(self.W.T @ self.planted)) > 1e-10:
            raise ValueError('W must be finite and orthogonal to planted state')

    @classmethod
    def generate(cls, n=20, alpha=0.05, seed=0):
        m = int(round(n * alpha))
        if n < 2 or m < 1 or abs(n * alpha - m) > 1e-10:
            raise ValueError('alpha*N must be a positive integer; no implicit rounding')
        rng = np.random.default_rng(seed)
        z = rng.normal(size=(n, m))
        w = np.sqrt(n / (n - 1)) * (z - z.mean(axis=0))
        return cls(w, np.ones(n, dtype=np.int8), seed)

    @property
    def n(self):
        return self.W.shape[0]

    @property
    def alpha(self):
        return self.W.shape[1] / self.n

    @property
    def J(self):
        j = -(self.W @ self.W.T) / self.n
        np.fill_diagonal(j, 0.0)
        return j

    @property
    def e0(self):
        return -float(np.sum(self.W**2)) / (2 * self.n)

    @property
    def digest(self):
        return hashlib.sha256(self.W.astype('<f8').tobytes() + self.planted.tobytes()).hexdigest()

    def energy(self, bits):
        bits = np.asarray(bits)
        if bits.shape[-1] != self.n or not np.all((bits == 0) | (bits == 1)):
            raise ValueError('energy expects binary configurations [..., N]')
        s = bits.astype(np.float64) * 2 - 1
        return np.sum((s @ self.W)**2, axis=-1) / (2 * self.n) + self.e0

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, W=self.W, J=self.J, planted=self.planted, seed=self.seed,
                 n=self.n, alpha=self.alpha, e0=self.e0, digest=self.digest,
                 convention='J=-WW^T/N, diagonal removed; E=-s^T J s/2')

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            instance = cls(f['W'], f['planted'], int(f['seed']))
            if instance.digest != str(f['digest']) or not np.array_equal(instance.J, f['J']):
                raise ValueError('instance integrity check failed')
        return instance


def enumerate_delta(instance, batch=65536):
    if instance.n > 24:
        raise ValueError('This exact enumerator is intentionally limited to N<=24')
    delta = np.empty(1 << instance.n, dtype=np.float64)
    for lo in range(0, len(delta), batch):
        hi = min(lo + batch, len(delta))
        s = bits_from_ids(np.arange(lo, hi), instance.n).astype(np.float64) * 2 - 1
        delta[lo:hi] = np.sum((s @ instance.W)**2, axis=1) / (2 * instance.n)
    return delta


def exact_thermo(delta, e0, n, beta):
    beta = float(beta)
    if beta < 0 or not np.isfinite(beta):
        raise ValueError('beta must be finite and nonnegative')
    lr = logsumexp(-beta * delta)
    p = np.exp(-beta * delta - lr)
    mu = float(p @ delta)
    var = float(p @ ((delta - mu)**2))
    logz = float(-beta * e0 + lr)
    return dict(beta=beta, logZ=logz, F=-logz/beta if beta else -float('inf'),
                f=-logz/(beta*n) if beta else -float('inf'), U=e0+mu,
                var_E=var, Cv=beta**2*var, cv=beta**2*var/n)


def anchors_from_distance(grid, distance, delta_s):
    grid, distance = np.asarray(grid), np.asarray(distance)
    if delta_s <= 0 or len(grid) < 2 or len(grid) != len(distance):
        raise ValueError('invalid anchor arguments')
    if np.any(np.diff(grid) <= 0) or np.any(np.diff(distance) < 0):
        raise ValueError('grid must increase; distance must be nondecreasing')
    distance = distance - distance[0]
    targets = np.arange(delta_s, distance[-1], delta_s)
    mids = np.interp(targets, distance, grid) if len(targets) else []
    anchors = [float(grid[0])]
    for x in mids:
        if x - anchors[-1] > 1e-10 and grid[-1] - x > 1e-10:
            anchors.append(float(x))
    anchors.append(float(grid[-1]))
    return np.array(anchors)


def choose_anchors(delta, e0, n, beta_min, beta_max, delta_s, grid_size=257):
    if not 0 < beta_min < beta_max:
        raise ValueError('need 0 < beta_min < beta_max')
    grid = np.linspace(beta_min, beta_max, grid_size)
    speed = np.array([np.sqrt(exact_thermo(delta, e0, n, b)['var_E']) for b in grid])
    distance = cumulative_trapezoid(speed, grid, initial=0.)
    anchors = anchors_from_distance(grid, distance, delta_s)
    return dict(betas=anchors.tolist(), delta_s=delta_s, beta_min=beta_min,
                beta_max=beta_max, total_distance=float(distance[-1]),
                grid_size=grid_size, rule='cumulative sqrt(Var(E)); interpolate triggers; retain endpoints')


def prepare(out, n=20, alpha=0.05, seed=0, warm_ds=0.2, cold_ds=0.1):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'instance.npz').exists():
        instance = WPE.load(out / 'instance.npz')
        if instance.n != n or instance.alpha != alpha or instance.seed != seed:
            raise ValueError('existing instance disagrees with requested configuration')
    else:
        instance = WPE.generate(n, alpha, seed)
        instance.save(out / 'instance.npz')
    delta = enumerate_delta(instance)
    np.savez(out / 'exact.npz', delta=delta, e0=instance.e0, n=n, instance_hash=instance.digest)
    spec = {'instance_hash': instance.digest, 'n': n, 'alpha': alpha, 'instance_seed': seed, 'regions': {}}
    for name, lo, hi, ds in [('warm',.25,2.,warm_ds), ('cold',50.,100.,cold_ds)]:
        coarse = choose_anchors(delta,instance.e0,n,lo,hi,ds,129)
        fine = choose_anchors(delta,instance.e0,n,lo,hi,ds,257)
        if len(coarse['betas']) != len(fine['betas']):
            raise RuntimeError('anchor counts not converged; refine integration')
        err = float(np.max(np.abs(np.array(coarse['betas'])-np.array(fine['betas']))))
        fine['grid_refinement_max_beta_change'] = err
        if err > 1e-3:
            raise RuntimeError('anchor locations not converged; refine integration')
        eval_betas = np.linspace(lo,hi,71 if name=='warm' else 101)
        fine['eval_betas'] = eval_betas.tolist()
        spec['regions'][name] = fine
        rows = [exact_thermo(delta,instance.e0,n,b) for b in eval_betas]
        columns = ['beta','logZ','F','f','U','Cv','cv']
        np.savetxt(out/f'exact_{name}.csv',[[r[k] for k in columns] for r in rows],delimiter=',',header=','.join(columns),comments='')
    (out/'experiment.json').write_text(json.dumps(spec,indent=2))
    return spec
