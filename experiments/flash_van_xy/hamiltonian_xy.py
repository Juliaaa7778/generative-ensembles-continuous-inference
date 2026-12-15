"""
2D XY model Hamiltonian.

    E(x) = -J * sum_{<i,j>} cos(x_i - x_j)

with angles x_i in [-pi, pi] on an L x L square lattice with periodic boundary
conditions. This matches the convention of the VaTD reference implementation
(source/xy.py, class XYbreakSym), which builds the energy from the periodic
hypercube adjacency matrix; the equivalence was verified numerically to
float32 round-off.

Following VaTD, the global U(1) symmetry is broken by pinning the first angle
to 0, so the model has n_free = L*L - 1 free angles.
"""

import torch


class XYHamiltonian:
    def __init__(self, L: int, device: torch.device, J: float = 1.0):
        self.L = L
        self.n = L * L
        self.n_free = self.n - 1
        self.J = J
        self.device = device

    def energy(self, angles: torch.Tensor) -> torch.Tensor:
        """
        Args:
            angles: [B, L*L] full angle configurations (site 0 included).
        Returns:
            [B] energies.
        """
        a = angles.view(-1, self.L, self.L)
        right = torch.cos(a - a.roll(-1, dims=2)).sum(dim=(1, 2))
        down = torch.cos(a - a.roll(-1, dims=1)).sum(dim=(1, 2))
        return -self.J * (right + down)

    def energy_from_free(self, free_angles: torch.Tensor) -> torch.Tensor:
        """Energy from the L*L-1 free angles, prepending the pinned angle 0."""
        B = free_angles.shape[0]
        pin = torch.zeros(B, 1, device=free_angles.device, dtype=free_angles.dtype)
        return self.energy(torch.cat([pin, free_angles], dim=1))

    def magnetization_sq(self, angles: torch.Tensor) -> torch.Tensor:
        """Squared magnetization per spin, m^2 = |(1/N) sum_i e^{i x_i}|^2."""
        a = angles.view(-1, self.n)
        return a.cos().mean(dim=1) ** 2 + a.sin().mean(dim=1) ** 2

    def __repr__(self) -> str:
        return (f"XYHamiltonian(L={self.L}, n={self.n}, n_free={self.n_free}, "
                f"J={self.J}, PBC, first angle pinned)")
