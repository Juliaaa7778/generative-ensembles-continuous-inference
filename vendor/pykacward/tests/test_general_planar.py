"""Tests for general planar graph sampling via Kac-Ward method.

Boltzmann exactness: log P(s) == -beta * E(s) - logZ for arbitrary planar graphs.
logZ validation: compare PlanarIsing.logZ against brute-force enumeration.
Structural tests: verify sampler output format and reproducibility.
"""

import networkx as nx
import numpy as np
import pytest
from conftest import (
    brute_force_logZ,
    make_circular_ladder,
    make_cubical,
    make_cycle,
    make_k4,
    make_ladder,
    make_octahedral,
    make_random_planar,
    make_relabeled_grid,
    make_wheel,
)

from pykacward import PlanarIsing, logZ, sampler


def _ising_energy(G, config):
    """Compute E = -sum J_ij s_i s_j for a dict config on arbitrary graph."""
    return -sum(G[i][j]["weight"] * config[i] * config[j] for i, j in G.edges())


# ===== Existing tests (unchanged) =====


def test_boltzmann_k4():
    """K4 with mixed couplings: log P(s) == -beta*E(s) - logZ."""
    G = make_k4()
    beta = 1.0
    config, log_prob = sampler(G, beta)
    expected = -beta * _ising_energy(G, config) - logZ(G, beta)
    np.testing.assert_allclose(log_prob, expected, rtol=1e-10)


def test_boltzmann_k4_spin_glass():
    """K4 with random +/-1 couplings: log P(s) == -beta*E(s) - logZ."""
    rng = np.random.default_rng(42)
    G = nx.complete_graph(4)
    for u, v in G.edges():
        G[u][v]["weight"] = rng.choice([-1, 1])
    beta = 0.44
    config, log_prob = sampler(G, beta)
    expected = -beta * _ising_energy(G, config) - logZ(G, beta)
    np.testing.assert_allclose(log_prob, expected, rtol=1e-10)


def test_boltzmann_diamond():
    """Diamond graph (K4 minus one edge) with mixed couplings: log P(s) == -beta*E(s) - logZ."""
    G = nx.Graph()
    G.add_edge(0, 1, weight=1.0)
    G.add_edge(0, 2, weight=-0.5)
    G.add_edge(0, 3, weight=0.7)
    G.add_edge(1, 2, weight=0.8)
    G.add_edge(2, 3, weight=1.1)
    beta = 0.8
    config, log_prob = sampler(G, beta)
    expected = -beta * _ising_energy(G, config) - logZ(G, beta)
    np.testing.assert_allclose(log_prob, expected, rtol=1e-10)


def test_sample_reproducible_with_seed():
    """Same seed should produce identical samples."""
    G = make_k4()
    beta = 1.0

    state = np.random.get_state()
    np.random.seed(99)
    config1, lp1 = sampler(G, beta)

    np.random.seed(99)
    config2, lp2 = sampler(G, beta)
    np.random.set_state(state)

    assert config1 == config2
    np.testing.assert_allclose(lp1, lp2, rtol=1e-12)


# ===== Tier 1: logZ validation via brute force =====

# Parametrized logZ tests: each tuple is (graph_builder, id_string)
_SMALL_LOGZ_GRAPHS = [
    (lambda: make_wheel(5, 1.0), "wheel5"),
    (lambda: make_wheel(8, 1.0), "wheel8"),
    (lambda: make_octahedral(1.0), "octahedral"),
    (lambda: make_cubical(1.0), "cubical"),
    (lambda: make_cycle(6, 1.0), "cycle6"),
    (lambda: make_cycle(8, 1.0), "cycle8"),
    (lambda: make_cycle(10, 1.0), "cycle10"),
    (lambda: make_ladder(5, 1.0), "ladder5"),
    (lambda: make_circular_ladder(3, 1.0), "circ_ladder3"),
    (lambda: make_circular_ladder(4, 1.0), "circ_ladder4"),
    (lambda: make_relabeled_grid(3, 1.0), "relabel_grid3x3"),
]


@pytest.mark.parametrize("graph_builder,gid", _SMALL_LOGZ_GRAPHS, ids=[g[1] for g in _SMALL_LOGZ_GRAPHS])
@pytest.mark.parametrize("beta", [0.1, 0.44, 1.0, 2.0])
def test_logZ_bruteforce_uniform(graph_builder, gid, beta):
    """logZ matches brute force for uniform-weight planar graphs at multiple temperatures."""
    G = graph_builder()
    model = PlanarIsing(G)
    expected = brute_force_logZ(G, beta)
    actual = model.logZ(beta)
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_logZ_bruteforce_relabeled_grid4x4():
    """logZ on 4x4 relabeled grid (16 nodes) at beta=0.44."""
    G = make_relabeled_grid(4, 1.0)
    beta = 0.44
    expected = brute_force_logZ(G, beta)
    actual = logZ(G, beta)
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_logZ_bruteforce_wheel5_spinglass():
    """logZ on wheel(5) with random Gaussian couplings."""
    rng = np.random.default_rng(123)
    G = make_wheel(5)
    for u, v in G.edges():
        G[u][v]["weight"] = rng.normal(0, 1)
    for beta in [0.3, 0.8]:
        expected = brute_force_logZ(G, beta)
        actual = logZ(G, beta)
        np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_logZ_bruteforce_octahedral_spinglass():
    """logZ on octahedral graph with random Gaussian couplings."""
    rng = np.random.default_rng(456)
    G = make_octahedral()
    for u, v in G.edges():
        G[u][v]["weight"] = rng.normal(0, 1)
    for beta in [0.2, 0.6, 1.5]:
        expected = brute_force_logZ(G, beta)
        actual = logZ(G, beta)
        np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_logZ_bruteforce_wheel5_zero_weights():
    """logZ on wheel(5) with some zero-weight edges (equivalent to missing edges)."""
    G = make_wheel(5, 1.0)
    edges = list(G.edges())
    for u, v in edges[:3]:
        G[u][v]["weight"] = 0.0
    beta = 0.5
    expected = brute_force_logZ(G, beta)
    actual = logZ(G, beta)
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


# ===== Tier 2: Boltzmann exactness tests =====

_BOLTZMANN_GRAPHS = [
    (lambda: make_wheel(5, 1.0), "wheel5"),
    (lambda: make_wheel(8, 1.0), "wheel8"),
    (lambda: make_octahedral(1.0), "octahedral"),
    (lambda: make_cycle(6, 1.0), "cycle6"),
    (lambda: make_ladder(5, 1.0), "ladder5"),
]


@pytest.mark.parametrize("graph_builder,gid", _BOLTZMANN_GRAPHS, ids=[g[1] for g in _BOLTZMANN_GRAPHS])
def test_boltzmann_general(graph_builder, gid):
    """log P(s) == -beta*E(s) - logZ for small planar graphs."""
    rng_state = np.random.get_state()
    np.random.seed(42)
    try:
        G = graph_builder()
        for beta in [0.3, 0.6, 1.2]:
            config, log_prob = sampler(G, beta)
            expected = -beta * _ising_energy(G, config) - logZ(G, beta)
            np.testing.assert_allclose(log_prob, expected, rtol=1e-10, err_msg=f"gid={gid}, beta={beta}")
    finally:
        np.random.set_state(rng_state)


def test_boltzmann_relabeled_grid3x3():
    """Boltzmann exactness on 3x3 relabeled grid."""
    rng_state = np.random.get_state()
    np.random.seed(7)
    try:
        G = make_relabeled_grid(3, 1.0)
        beta = 0.44
        config, log_prob = sampler(G, beta)
        expected = -beta * _ising_energy(G, config) - logZ(G, beta)
        np.testing.assert_allclose(log_prob, expected, rtol=1e-10)
    finally:
        np.random.set_state(rng_state)


def test_boltzmann_circular_ladder4():
    """Boltzmann exactness on circular ladder with 4 rungs."""
    rng_state = np.random.get_state()
    np.random.seed(13)
    try:
        G = make_circular_ladder(4, 0.8)
        beta = 0.7
        config, log_prob = sampler(G, beta)
        expected = -beta * _ising_energy(G, config) - logZ(G, beta)
        np.testing.assert_allclose(log_prob, expected, rtol=1e-10)
    finally:
        np.random.set_state(rng_state)


# ===== Randomized Boltzmann-exactness property test (safety net for optimizations) =====


def test_boltzmann_random_planar_property():
    """~20 random connected planar graphs (n in [6,14], Gaussian weights) x beta in [0.3,1.5]:
    log P(s) == -beta*E(s) - logZ must hold exactly. Safety net for all later optimization."""
    rng = np.random.default_rng(20260821)
    n_graphs = 20
    for g in range(n_graphs):
        n = int(rng.integers(6, 15))
        G = make_random_planar(n, rng)
        assert nx.is_connected(G) and nx.check_planarity(G)[0]
        model = PlanarIsing(G)
        for beta in [0.3, 0.8, 1.5]:
            rng_state = np.random.get_state()
            np.random.seed(g)
            try:
                config, log_prob = model.sample(beta)
            finally:
                np.random.set_state(rng_state)
            expected = -beta * _ising_energy(G, config) - model.logZ(beta)
            np.testing.assert_allclose(log_prob, expected, rtol=1e-10, err_msg=f"graph #{g} (n={n}), beta={beta}")


# ===== Regression: PlanarIsing on coordinate-labeled grids =====


def _make_coord_grid(L, weight=1.0):
    """Create LxL grid keeping (int, int) coordinate node labels, forcing PlanarIsing."""
    G = nx.grid_2d_graph(L, L)
    for u, v in G.edges():
        G[u][v]["weight"] = weight
    return G


@pytest.mark.parametrize("L", [3, 4, 6])
def test_boltzmann_coord_grid_planar_ising(L):
    """Regression: PlanarIsing on coordinate-labeled grids must sample without
    crashing (canonical_ordering dead-ends on these) and satisfy Boltzmann exactness."""
    rng_state = np.random.get_state()
    np.random.seed(1234)
    try:
        G = _make_coord_grid(L, 1.0)
        model = PlanarIsing(G)
        beta = 0.44
        config, log_prob = model.sample(beta)
        expected = -beta * _ising_energy(G, config) - model.logZ(beta)
        np.testing.assert_allclose(log_prob, expected, rtol=1e-10, err_msg=f"L={L}")
        assert set(config.keys()) == set(G.nodes())
        assert all(v in (-1, 1) for v in config.values())
    finally:
        np.random.set_state(rng_state)


# ===== Tier 3: Structural + reproducibility tests =====

_MEDIUM_GRAPHS = [
    (lambda: make_wheel(12, 1.0), "wheel12"),
    (lambda: make_wheel(15, 1.0), "wheel15"),
    (lambda: make_wheel(20, 1.0), "wheel20"),
    (lambda: make_ladder(8, 1.0), "ladder8"),
    (lambda: make_ladder(10, 1.0), "ladder10"),
    (lambda: make_relabeled_grid(5, 1.0), "relabel_grid5x5"),
]


@pytest.mark.parametrize("graph_builder,gid", _MEDIUM_GRAPHS, ids=[g[1] for g in _MEDIUM_GRAPHS])
def test_sample_structural(graph_builder, gid):
    """Sampler produces valid output: dict of correct size with ±1 values, logZ is finite."""
    G = graph_builder()
    model = PlanarIsing(G)
    beta = 0.44
    lz = model.logZ(beta)
    assert np.isfinite(lz)

    np.random.seed(0)
    config, log_prob = sampler(G, beta)

    assert isinstance(config, dict)
    assert len(config) == G.number_of_nodes()
    assert set(config.keys()) == set(G.nodes())
    assert all(v in (-1, 1) for v in config.values())
    assert np.isfinite(log_prob)


def test_sample_structural_icosahedral():
    """Icosahedral graph (12 nodes, 30 edges) — highly connected planar graph."""
    G = nx.icosahedral_graph()
    for u, v in G.edges():
        G[u][v]["weight"] = 1.0
    model = PlanarIsing(G)
    beta = 0.5
    lz = model.logZ(beta)
    assert np.isfinite(lz)

    np.random.seed(0)
    config, log_prob = sampler(G, beta)
    assert len(config) == 12
    assert all(v in (-1, 1) for v in config.values())


def test_sample_reproducible_wheel():
    """Same seed produces identical samples on wheel(10)."""
    G = make_wheel(10, 1.0)
    beta = 0.6

    state = np.random.get_state()
    np.random.seed(77)
    config1, lp1 = sampler(G, beta)

    np.random.seed(77)
    config2, lp2 = sampler(G, beta)
    np.random.set_state(state)

    assert config1 == config2
    np.testing.assert_allclose(lp1, lp2, rtol=1e-12)


def test_sample_multiple_betas_same_model():
    """Multiple betas on same PlanarIsing instance produce valid results."""
    G = make_wheel(8, 0.7)
    model = PlanarIsing(G)

    for beta in [0.1, 0.3, 0.5, 0.8, 1.5]:
        np.random.seed(10)
        config, log_prob = model.sample(beta)
        expected_lp = -beta * _ising_energy(G, config) - model.logZ(beta)
        np.testing.assert_allclose(log_prob, expected_lp, rtol=1e-10)


# ===== Input validation guards =====


def test_disconnected_graph_rejected_at_init():
    """Disconnected input (int labels) must raise a clear ValueError at construction
    instead of failing later during sampling."""
    G = nx.Graph()
    G.add_edge(0, 1, weight=1.0)
    G.add_edge(1, 2, weight=1.0)
    G.add_edge(3, 4, weight=1.0)  # second component
    with pytest.raises(ValueError, match="connected"):
        PlanarIsing(G)


def test_disconnected_coord_graph_rejected_at_init():
    """Disconnected input with (x, y) coordinate labels previously slipped past
    construction (no planarity check on that path) and crashed at sample() time."""
    G = nx.Graph()
    G.add_edge((0, 0), (0, 1), weight=1.0)
    G.add_edge((1, 0), (1, 1), weight=1.0)  # second component
    with pytest.raises(ValueError, match="connected"):
        PlanarIsing(G)


def test_ghost_label_collision_raises_on_sample():
    """A real node labeled (-1, -1) collides with the GHOST sentinel inside
    _compute_log_ratio_fresh; sample() must raise instead of silently treating
    the real node as the auxiliary ghost spin."""
    G = nx.Graph()
    G.add_edge((-1, -1), (0, 0), weight=1.0)
    G.add_edge((0, 0), (1, 1), weight=1.0)
    G.add_edge((-1, -1), (1, 1), weight=1.0)
    model = PlanarIsing(G)
    assert np.isfinite(model.logZ(0.44))  # logZ never uses the ghost sentinel
    with pytest.raises(ValueError, match="GHOST"):
        model.sample(0.44)
