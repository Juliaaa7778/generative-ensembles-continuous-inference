"""Tests for specific_heat via analytical derivatives."""

import networkx as nx
import numpy as np
import pytest

from pykacward import LatticeIsing, PlanarIsing, specific_heat
from pykacward.partition_func import logZ


def _make_square_lattice(L, weight=1):
    G = nx.grid_2d_graph(L, L)
    for u, v in G.edges():
        G[u][v]["weight"] = weight
    return G


def test_specific_heat_scalar():
    """Basic scalar specific heat computation on a small lattice."""
    G = _make_square_lattice(4)
    C = specific_heat(G, 0.44)
    assert isinstance(C, float)
    assert C > 0


def test_specific_heat_matches_functional():
    """LatticeIsing.specific_heat matches the convenience function."""
    G = _make_square_lattice(4)
    beta = 0.44
    C_method = LatticeIsing(G).specific_heat(beta)
    C_func = specific_heat(G, beta)
    np.testing.assert_allclose(C_method, C_func, rtol=1e-10)


def test_specific_heat_finite_difference():
    r"""Cross-check C against finite-difference approximation of :math:`d^2\ln Z / d\beta^2`."""
    G = _make_square_lattice(4)
    beta = 0.44
    eps = 1e-4

    model = LatticeIsing(G)
    lnZ_plus = model.logZ(beta + eps)
    lnZ_center = model.logZ(beta)
    lnZ_minus = model.logZ(beta - eps)

    # C = beta^2 * d^2lnZ/dbeta^2 ≈ beta^2 * [lnZ(beta+eps) - 2*lnZ(beta) + lnZ(beta-eps)] / eps^2
    d2logz_fd = (lnZ_plus - 2 * lnZ_center + lnZ_minus) / eps**2
    C_fd = beta**2 * d2logz_fd

    C_exact = model.specific_heat(beta)
    np.testing.assert_allclose(C_exact, C_fd, rtol=1e-4)


def test_specific_heat_beta_zero():
    r"""C -> 0 as :math:`\beta \to 0` (high-temperature limit, no correlations)."""
    G = _make_square_lattice(4)
    C = specific_heat(G, 0.0)
    np.testing.assert_allclose(C, 0.0, atol=1e-10)


def test_specific_heat_non_negative():
    r"""Specific heat should be non-negative for all :math:`\beta` (thermodynamic stability)."""
    G = _make_square_lattice(4)
    model = LatticeIsing(G)
    betas = np.linspace(0.01, 1.0, 20)
    C = np.array([model.specific_heat(b) for b in betas])
    assert np.all(C >= -1e-10), f"Negative specific heat found: {C[C < 0]}"


def test_specific_heat_peak_near_critical():
    r"""Peak of C/N should be near Onsager :math:`\beta_c \approx 0.4407` for square lattice."""
    L = 8
    G = _make_square_lattice(L)
    model = LatticeIsing(G)
    betas = np.linspace(0.2, 0.7, 50)
    C = np.array([model.specific_heat(b) for b in betas])
    C_per_spin = C / L**2

    beta_c = np.log(1 + np.sqrt(2)) / 2  # ≈ 0.4407
    idx_peak = np.argmax(C_per_spin)
    # The peak shifts from beta_c for finite L, but should be within ~0.1
    assert abs(betas[idx_peak] - beta_c) < 0.15, (
        f"Peak at beta={betas[idx_peak]:.3f}, expected near beta_c={beta_c:.3f}"
    )


def test_specific_heat_triangular():
    """Specific heat on a triangular lattice."""
    from pykacward import create_triangular_lattice

    G = create_triangular_lattice(4)
    for u, v in G.edges():
        G[u][v]["weight"] = 1.0
    model = LatticeIsing(G)
    C = model.specific_heat(0.5)
    assert np.isfinite(C)
    assert C > 0

    # Finite-difference cross-check
    beta = 0.5
    eps = 1e-4
    d2logz_fd = (model.logZ(beta + eps) - 2 * model.logZ(beta) + model.logZ(beta - eps)) / eps**2
    C_fd = beta**2 * d2logz_fd
    np.testing.assert_allclose(C, C_fd, rtol=1e-4)


def test_specific_heat_k4():
    """Specific heat on K4 (complete graph on 4 nodes), a non-lattice planar graph."""
    from conftest import make_k4

    G = make_k4()
    model = PlanarIsing(G)
    beta = 0.8
    C = model.specific_heat(beta)
    assert isinstance(C, float)
    assert C > 0

    # Finite-difference cross-check
    eps = 1e-4
    d2logz_fd = (model.logZ(beta + eps) - 2 * model.logZ(beta) + model.logZ(beta - eps)) / eps**2
    C_fd = beta**2 * d2logz_fd
    np.testing.assert_allclose(C, C_fd, rtol=1e-4)


def test_specific_heat_spin_glass():
    """Specific heat works with random (spin-glass) couplings."""
    L = 4
    G = nx.grid_2d_graph(L, L)
    rng = np.random.default_rng(123)
    for u, v in G.edges():
        G[u][v]["weight"] = rng.standard_normal()

    C = LatticeIsing(G).specific_heat(0.5)
    assert np.isfinite(C)
    assert C > 0


def test_specific_heat_large_lattice():
    """Specific heat on a larger lattice (was impossible with dense AD method)."""
    L = 32
    G = _make_square_lattice(L)
    model = LatticeIsing(G)
    C = model.specific_heat(0.44)
    assert np.isfinite(C)
    assert C > 0
    # Sanity check: C/N should be reasonable
    assert 0 < C / L**2 < 2.0
