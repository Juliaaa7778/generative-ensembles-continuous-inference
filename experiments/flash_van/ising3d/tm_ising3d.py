"""
Exact log Z for the 3D Ising model by layer-by-layer transfer matrix.

The 3D Ising model has no closed-form solution and Kac-Ward applies only to
planar graphs, so the ground truth here is a numerically exact contraction
rather than an analytic formula.

Write the L x L x L lattice as L layers of L^2 spins stacked along z, with open
boundaries in z. Then

    Z = sum_{s_1..s_L} prod_z A(s_z) * prod_z exp(K sum_i s_{z,i} s_{z+1,i}),
    A(s) = exp(K * S2_intra(s) + B * S1(s)),

where S2_intra is the in-layer nearest-neighbour sum. The interlayer factor is a
product over the L^2 columns of the same 2x2 matrix,

    M = [[e^K, e^-K], [e^-K, e^K]] = e^K * [[1, t], [t, 1]],   t = e^{-2K},

so the transfer operator is a Kronecker product of L^2 two-by-two blocks. Applying
it to a vector is L^2 contractions of a rank-L^2 tensor along one axis each, i.e.
O(L^2 * 2^{L^2}) work instead of the O(4^{L^2}) an explicit matrix would cost.
That is what makes L = 4 (2^16 states) and L = 5 (2^25 states) reachable.

Factoring e^K out of M keeps every entry of the applied block in [0, 2], so the
propagation runs in a scaled representation with an accumulated log offset and
never overflows, even at large K.
"""

import numpy as np
import torch


def _layer_pairs(L: int, boundary: str):
    """Nearest-neighbour pairs of flattened site indices within one L x L layer."""
    idx = np.arange(L * L).reshape(L, L)
    pairs = []
    for a, b in zip(idx[:, :-1].ravel(), idx[:, 1:].ravel()):
        pairs.append((a, b))
    for a, b in zip(idx[:-1, :].ravel(), idx[1:, :].ravel()):
        pairs.append((a, b))
    if boundary == "PBC":
        for a, b in zip(idx[:, -1].ravel(), idx[:, 0].ravel()):
            pairs.append((a, b))
        for a, b in zip(idx[-1, :].ravel(), idx[0, :].ravel()):
            pairs.append((a, b))
    return np.asarray(pairs, dtype=np.int64)


def layer_stats(L: int, boundary: str, device, chunk: int = 1 << 22):
    """
    (S2_intra, S1) for every one of the 2^{L^2} layer configurations.

    Bit b of the state index holds site b, with 0 -> spin -1 and 1 -> +1. Built in
    chunks so that L = 5 (2^25 states) does not need the full spin table resident.
    """
    n = L * L
    nstate = 1 << n
    pairs = torch.from_numpy(_layer_pairs(L, boundary)).to(device)
    S2 = torch.empty(nstate, dtype=torch.float64, device=device)
    S1 = torch.empty(nstate, dtype=torch.float64, device=device)
    shifts = torch.arange(n, device=device)

    for start in range(0, nstate, chunk):
        stop = min(start + chunk, nstate)
        ids = torch.arange(start, stop, device=device, dtype=torch.int64)
        # [c, n] spins in {-1, +1}
        spins = (((ids.unsqueeze(1) >> shifts) & 1) * 2 - 1).to(torch.float64)
        S1[start:stop] = spins.sum(dim=1)
        S2[start:stop] = (spins[:, pairs[:, 0]] * spins[:, pairs[:, 1]]).sum(dim=1)
        del spins
    return S2, S1


def _apply_interlayer(v: torch.Tensor, t: float, n: int):
    """
    Multiply v by the Kronecker product of n copies of [[1, t], [t, 1]].

    v is viewed as a rank-n tensor with two levels per axis; each axis is mixed in
    turn. Working on the last axis and rotating keeps every contraction a single
    contiguous matmul.
    """
    x = v.view(*([2] * n))
    blk = torch.tensor([[1.0, t], [t, 1.0]], dtype=v.dtype, device=v.device)
    for _ in range(n):
        x = torch.matmul(x, blk)          # mix the current last axis
        x = x.movedim(-1, 0)              # rotate so each axis is hit once
    return x.reshape(-1)


def logZ_3d(K, B, L, boundary_intra="PBC", device="cuda", verbose=False):
    """
    Exact log Z of the L^3 Ising model at natural parameters (K, B).

    Target family p~(s) = exp(K * S2(s) + B * S1(s)) with S2 the full 3D
    nearest-neighbour sum, matching the convention of hamiltonian_field.py. The z
    direction is always open; boundary_intra sets the in-layer condition, so
    'OBC' gives a fully open cube.

    Returns a Python float.
    """
    n = L * L
    dev = torch.device(device)
    S2, S1 = layer_stats(L, boundary_intra, dev)

    logA = K * S2 + B * S1                        # in-layer weight per state
    del S2, S1

    # scaled representation: true vector = exp(offset) * v
    offset = float(logA.max())
    v = torch.exp(logA - offset)
    t = float(np.exp(-2.0 * K))

    for _ in range(L - 1):
        v = _apply_interlayer(v, t, n)
        offset += n * K                           # the e^K pulled out of each block
        v = v * torch.exp(logA - float(logA.max()))
        offset += float(logA.max())
        m = float(v.max())
        v = v / m
        offset += float(np.log(m))
        if verbose:
            print(f"  offset={offset:.6f}")

    return offset + float(torch.log(v.sum()))


def logZ_3d_brute(K, B, L, boundary_intra="PBC", device="cuda", chunk=1 << 20):
    """
    Reference by direct enumeration of all 2^{L^3} configurations. Only usable for
    L <= 3; exists to validate logZ_3d.
    """
    N = L ** 3
    dev = torch.device(device)
    shifts = torch.arange(N, device=dev)
    idx = np.arange(N).reshape(L, L, L)
    pairs = []
    for ax in range(3):
        a = np.take(idx, np.arange(L - 1), axis=ax).ravel()
        b = np.take(idx, np.arange(1, L), axis=ax).ravel()
        pairs += list(zip(a, b))
        if boundary_intra == "PBC" and ax in (1, 2):   # z (axis 0) stays open
            a = np.take(idx, [L - 1], axis=ax).ravel()
            b = np.take(idx, [0], axis=ax).ravel()
            pairs += list(zip(a, b))
    pairs = torch.from_numpy(np.asarray(pairs, dtype=np.int64)).to(dev)

    acc = []
    for start in range(0, 1 << N, chunk):
        stop = min(start + chunk, 1 << N)
        ids = torch.arange(start, stop, device=dev, dtype=torch.int64)
        spins = (((ids.unsqueeze(1) >> shifts) & 1) * 2 - 1).to(torch.float64)
        S2 = (spins[:, pairs[:, 0]] * spins[:, pairs[:, 1]]).sum(dim=1)
        S1 = spins.sum(dim=1)
        acc.append(torch.logsumexp(K * S2 + B * S1, dim=0))
        del spins, S2, S1
    return float(torch.logsumexp(torch.stack(acc), dim=0))
