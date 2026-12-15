"""
2D Ising model in an external field, written in natural parameters.

The point of this file is that no "energy" ever needs to be named. The target
family is

    p~(s) = exp(K * S2(s) + B * S1(s)),
    S2(s) = sum_<ij> s_i s_j,   S1(s) = sum_i s_i,

a two-parameter exponential family with sufficient statistics (S2, S1) and
natural parameters

    (K, B) = (beta, beta * h).

Everything the training loop and the anchor-placement rule need is expressible
in terms of those statistics:

  * the variational objective is  <log q(s) - K S2 - B S1>,  whose minimum is
    -log Z(K, B);
  * the Fisher metric is Cov[(S2, S1)], because d/d(K,B) log p~ = (S2, S1).

For contact with the usual physical convention, H = -S2 - h * S1 and
K S2 + B S1 = -beta H, so the free energy per site is
    f = -log Z / (beta N) = -log Z / (K N)
whenever K = beta > 0. The code keeps (K, B) as primary and converts only when
reporting.

Note there is no Z2 symmetry at B != 0: S1(-s) = -S1(s), so p~(s) != p~(-s).
Any spin-flip symmetrisation must be disabled when the field is on.
"""

import torch


class FieldIsingHamiltonian:
    """
    Sufficient statistics of the 2D Ising model in a field on an L x L lattice.

    Args:
        L: linear lattice size.
        device: torch device.
        boundary: 'PBC' (torus, matches the transfer-matrix ground truth) or
            'OBC'.
    """

    def __init__(self, L: int, device: torch.device, boundary: str = "PBC"):
        self.L = L
        self.n = L * L
        self.boundary = boundary
        self.device = device

    def stats(self, samples: torch.Tensor):
        """
        Sufficient statistics of spin configurations.

        Args:
            samples: [B, n] with values in {-1, +1}.
        Returns:
            (S2, S1), each [B] float tensors:
              S2 = sum over nearest-neighbour pairs of s_i s_j
              S1 = sum_i s_i
        """
        samples = samples.view(samples.shape[0], -1)
        assert samples.shape[1] == self.n
        cfgs = samples.view(-1, self.L, self.L)

        S2 = torch.sum(cfgs[:, :, : self.L - 1] * cfgs[:, :, 1:], dim=(1, 2))
        S2 = S2 + torch.sum(cfgs[:, : self.L - 1, :] * cfgs[:, 1:, :], dim=(1, 2))
        if self.boundary == "PBC":
            S2 = S2 + torch.sum(cfgs[:, :, 0] * cfgs[:, :, self.L - 1], dim=1)
            S2 = S2 + torch.sum(cfgs[:, 0, :] * cfgs[:, self.L - 1, :], dim=1)

        S1 = samples.sum(dim=1)
        return S2.to(torch.float32), S1.to(torch.float32)

    def log_ptilde(self, samples: torch.Tensor, K: torch.Tensor, B: torch.Tensor):
        """
        log p~(s) = K * S2 + B * S1, with K and B broadcastable against [B].
        This is the only quantity the training loss needs.
        """
        S2, S1 = self.stats(samples)
        return K * S2 + B * S1

    def energy(self, samples: torch.Tensor, h: float = 0.0) -> torch.Tensor:
        """
        Physical energy H = -S2 - h * S1, provided only for reporting and for
        cross-checks against the zero-field code path.
        """
        S2, S1 = self.stats(samples)
        return -S2 - h * S1

    def __repr__(self) -> str:
        return (f"FieldIsingHamiltonian(L={self.L}, n={self.n}, "
                f"boundary={self.boundary})")
