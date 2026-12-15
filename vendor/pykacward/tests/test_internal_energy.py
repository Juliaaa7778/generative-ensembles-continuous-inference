"""Tests for internal_energy via analytical derivatives."""

import networkx as nx
import numpy as np
import pytest

from pykacward import LatticeIsing, PlanarIsing, internal_energy
from pykacward.partition_func import logZ


def _make_square_lattice(L, weight=1):
    G = nx.grid_2d_graph(L, L)
    for u, v in G.edges():
        G[u][v]["weight"] = weight
    return G


def test_internal_energy_scalar():
    """Basic internal energy computation on a small lattice."""
    G = _make_square_lattice(4)
    U = internal_energy(G, 0.44)
    assert isinstance(U, float)
    assert np.isfinite(U)


def test_internal_energy_matches_functional():
    """LatticeIsing.internal_energy matches the convenience function."""
    G = _make_square_lattice(4)
    beta = 0.44
    U_method = LatticeIsing(G).internal_energy(beta)
    U_func = internal_energy(G, beta)
    np.testing.assert_allclose(U_method, U_func, rtol=1e-10)


def test_internal_energy_finite_difference():
    r"""Cross-check U against finite-difference: U = -d(logZ)/d(beta)."""
    G = _make_square_lattice(4)
    beta = 0.44
    eps = 1e-5

    model = LatticeIsing(G)
    lnZ_plus = model.logZ(beta + eps)
    lnZ_minus = model.logZ(beta - eps)

    U_fd = -(lnZ_plus - lnZ_minus) / (2 * eps)
    U_exact = model.internal_energy(beta)
    np.testing.assert_allclose(U_exact, U_fd, rtol=1e-4)


def test_internal_energy_beta_zero():
    """At beta=0 (infinite temperature), U=0 (no correlations)."""
    G = _make_square_lattice(4)
    U = internal_energy(G, 0.0)
    np.testing.assert_allclose(U, 0.0, atol=1e-10)


def test_internal_energy_k4_bruteforce():
    """Compare internal energy on K4 with brute-force enumeration."""
    from conftest import brute_force_internal_energy, make_k4

    G = make_k4()
    beta = 0.8
    U_exact = PlanarIsing(G).internal_energy(beta)
    U_brute = brute_force_internal_energy(G, beta)
    np.testing.assert_allclose(U_exact, U_brute, rtol=1e-8)


def test_internal_energy_consistency_with_cv():
    r"""Cross-check: dU/d(beta) ≈ -Cv / beta^2 via finite difference."""
    G = _make_square_lattice(4)
    beta = 0.44
    eps = 1e-5

    model = LatticeIsing(G)
    U_plus = model.internal_energy(beta + eps)
    U_minus = model.internal_energy(beta - eps)
    dU_dbeta = (U_plus - U_minus) / (2 * eps)

    Cv = model.specific_heat(beta)
    # U = -d(lnZ)/dβ, so dU/dβ = -d²(lnZ)/dβ² = -Cv/β²
    dU_dbeta_expected = -Cv / beta**2
    np.testing.assert_allclose(dU_dbeta, dU_dbeta_expected, rtol=1e-3)


def test_internal_energy_spin_glass():
    """Internal energy works with random (spin-glass) couplings."""
    L = 4
    G = nx.grid_2d_graph(L, L)
    rng = np.random.default_rng(42)
    for u, v in G.edges():
        G[u][v]["weight"] = rng.standard_normal()

    U = LatticeIsing(G).internal_energy(0.5)
    assert np.isfinite(U)

    # Cross-check with finite difference of logZ
    eps = 1e-5
    model = LatticeIsing(G)
    U_fd = -(model.logZ(0.5 + eps) - model.logZ(0.5 - eps)) / (2 * eps)
    np.testing.assert_allclose(U, U_fd, rtol=1e-4)


def test_internal_energy_planar_ising():
    """Internal energy works for PlanarIsing on K4."""
    from conftest import make_k4

    G = make_k4()
    model = PlanarIsing(G)
    U = model.internal_energy(0.5)
    assert isinstance(U, float)
    assert np.isfinite(U)

    # Finite-difference cross-check
    eps = 1e-5
    U_fd = -(model.logZ(0.5 + eps) - model.logZ(0.5 - eps)) / (2 * eps)
    np.testing.assert_allclose(U, U_fd, rtol=1e-4)
