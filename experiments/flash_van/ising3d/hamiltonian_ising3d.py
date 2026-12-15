"""
3D Ising model on an L x L x L lattice, in natural parameters.

Same exponential-family form as the 2D field code, so the anchor rule and the
training objective carry over verbatim:

    p~(s) = exp(K * S2(s) + B * S1(s)),
    S2(s) = sum_<ij> s_i s_j   (nearest neighbours in all three directions),
    S1(s) = sum_i s_i,
    (K, B) = (beta, beta * h).

The only thing that changes relative to 2D is the neighbour list: 3 bond
directions instead of 2, so 3N bonds under PBC instead of 2N. Nothing in the
network or the reweighting stage sees the dimensionality.

For contact with the usual physical convention, H = -S2 - h * S1, and
K S2 + B S1 = -beta H, so the free energy per site is f = -log Z / (K N) with
N = L^3 whenever K = beta > 0.

The z direction is always open here, to match tm_ising3d.py's ground truth, which
propagates layer by layer along z. The in-layer condition (x, y) is set by
`boundary`.
"""

import torch


class Ising3DHamiltonian:
    """
    Sufficient statistics of the 3D Ising model.

    Args:
        L: linear lattice size; the lattice is L x L x L with N = L^3 spins.
        device: torch device.
        boundary: 'PBC' or 'OBC' for the two in-layer directions. The stacking
            direction z is open either way, so 'PBC' means a torus in x, y and a
            slab in z -- exactly the geometry tm_ising3d.py contracts.
    """

    def __init__(self, L: int, device: torch.device, boundary: str = "PBC"):
        self.L = L
        self.n = L ** 3
        self.boundary = boundary
        self.device = device

    def stats(self, samples: torch.Tensor):
        """
        Args:
            samples: [B, N] with values in {-1, +1}, N = L^3, in (z, y, x) order
                (z slowest) to match tm_ising3d.py and unpatch3d.
        Returns:
            (S2, S1), each [B] float32.
        """
        samples = samples.view(samples.shape[0], -1)
        assert samples.shape[1] == self.n, f"expected {self.n} spins, got {samples.shape[1]}"
        L = self.L
        c = samples.view(-1, L, L, L)          # [B, z, y, x]

        # open bonds along each axis
        S2 = torch.sum(c[:, :, :, :-1] * c[:, :, :, 1:], dim=(1, 2, 3))      # x
        S2 = S2 + torch.sum(c[:, :, :-1, :] * c[:, :, 1:, :], dim=(1, 2, 3))  # y
        S2 = S2 + torch.sum(c[:, :-1, :, :] * c[:, 1:, :, :], dim=(1, 2, 3))  # z (always open)

        if self.boundary == "PBC":
            S2 = S2 + torch.sum(c[:, :, :, -1] * c[:, :, :, 0], dim=(1, 2))   # wrap x
            S2 = S2 + torch.sum(c[:, :, -1, :] * c[:, :, 0, :], dim=(1, 2))   # wrap y

        S1 = samples.sum(dim=1)
        return S2.to(torch.float32), S1.to(torch.float32)

    def log_ptilde(self, samples: torch.Tensor, K, B):
        """log p~(s) = K * S2 + B * S1; K, B broadcastable against [B]."""
        S2, S1 = self.stats(samples)
        return K * S2 + B * S1

    def energy(self, samples: torch.Tensor) -> torch.Tensor:
        """H = -S2, for reporting only (zero-field convention)."""
        S2, _ = self.stats(samples)
        return -S2

    def n_bonds(self) -> int:
        L = self.L
        open_bonds = 3 * L ** 3 - 3 * L ** 2       # (L-1) per axis per line
        return open_bonds + (2 * L ** 2 if self.boundary == "PBC" else 0)

    def __repr__(self) -> str:
        return (f"Ising3DHamiltonian(L={self.L}, N={self.n}, "
                f"boundary={self.boundary}, bonds={self.n_bonds()})")
