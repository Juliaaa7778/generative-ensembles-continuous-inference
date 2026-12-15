"""Tests for the LatticeIsing sampler and convenience sampler function."""

import networkx as nx
import numpy as np

from pykacward import (
    LatticeIsing,
    create_triangular_lattice,
    ising_energy_square,
    ising_energy_triangular,
    logZ,
    sampler,
)


def _square_graph(L, weight=1):
    G = nx.grid_2d_graph(L, L)
    for u, v in G.edges():
        G[u][v]["weight"] = weight
    return G


def test_sample_square_shape_and_values():
    L, beta = 6, 0.44
    G = _square_graph(L)
    config, log_prob = sampler(G, beta)

    assert config.shape == (L, L)
    assert set(np.unique(config)).issubset({-1, 1})


def test_sample_triangular_shape_and_values():
    L, beta = 6, 1.0
    G = create_triangular_lattice(L)
    for u, v in G.edges():
        G[u][v]["weight"] = -1
    config, log_prob = sampler(G, beta)

    assert config.shape == (L, L)
    assert set(np.unique(config)).issubset({-1, 1})


def test_sample_log_prob_bound():
    """Log probability of a sample should be <= 0."""
    G = _square_graph(6)
    config, log_prob = sampler(G, 0.44)
    assert log_prob <= 0.0


def test_sample_reproducible_with_seed():
    """Same seed should produce identical samples."""
    G = _square_graph(6)

    state = np.random.get_state()
    np.random.seed(123)
    config1, lp1 = sampler(G, 0.44)

    np.random.seed(123)
    config2, lp2 = sampler(G, 0.44)
    np.random.set_state(state)

    np.testing.assert_array_equal(config1, config2)
    np.testing.assert_allclose(lp1, lp2, rtol=1e-12)


def test_samplers_function_vs_class():
    """sampler(G, beta) and LatticeIsing(G).sample(beta) return same types and shapes."""
    L, beta = 6, 0.44
    G = _square_graph(L)

    config_fn, lp_fn = sampler(G, beta)
    config_cls, lp_cls = LatticeIsing(G).sample(beta)

    assert config_fn.shape == config_cls.shape == (L, L)
    assert isinstance(lp_fn, float) and isinstance(lp_cls, float)


def test_latticeising_multiple_betas():
    """LatticeIsing should support sampling at multiple betas without re-construction."""
    G = _square_graph(6)
    model = LatticeIsing(G)

    for beta in [0.3, 0.5, 1.0]:
        config, log_prob = model.sample(beta)
        assert config.shape == (6, 6)
        assert set(np.unique(config)).issubset({-1, 1})
        assert log_prob <= 0.0


# --- Boltzmann exactness tests: log P(s) == -beta * E(s) - logZ ---


def _ising_energy_weighted(graph, config):
    """Compute E = -sum J_ij s_i s_j for arbitrary edge weights."""
    energy = 0.0
    for u, v in graph.edges():
        i, j = u
        energy -= graph[u][v]["weight"] * config[i, j] * config[v[0], v[1]]
    return energy


def test_boltzmann_square_uniform():
    """Square lattice, uniform weights: log P(s) == -beta*E(s) - logZ."""
    L, beta = 8, 0.44
    G = _square_graph(L)

    config, log_prob = sampler(G, beta)
    exact_logZ = logZ(G, beta)
    energy = ising_energy_square(config)

    expected = -beta * energy - exact_logZ
    np.testing.assert_allclose(log_prob, expected, rtol=1e-10)


def test_boltzmann_square_spin_glass():
    """Square lattice, random +/-1 couplings: log P(s) == -beta*E(s) - logZ."""
    L, beta = 8, 0.44
    rng = np.random.default_rng(123)

    G = nx.grid_2d_graph(L, L)
    for u, v in G.edges():
        G[u][v]["weight"] = rng.choice([-1, 1])

    config, log_prob = sampler(G, beta)
    exact_logZ = logZ(G, beta)
    energy = _ising_energy_weighted(G, config)

    expected = -beta * energy - exact_logZ
    np.testing.assert_allclose(log_prob, expected, rtol=1e-10)


def test_boltzmann_triangular_uniform():
    """Triangular lattice, uniform weights: log P(s) == -beta*E(s) - logZ."""
    L, beta = 8, 1.0

    G = create_triangular_lattice(L)
    for u, v in G.edges():
        G[u][v]["weight"] = 1

    config, log_prob = sampler(G, beta)
    exact_logZ = logZ(G, beta)
    energy = ising_energy_triangular(config)

    expected = -beta * energy - exact_logZ
    np.testing.assert_allclose(log_prob, expected, rtol=1e-10)


def test_boltzmann_triangular_spin_glass():
    """Triangular lattice, random +/-1 couplings: log P(s) == -beta*E(s) - logZ."""
    L, beta = 6, 0.44
    rng = np.random.default_rng(789)

    G = create_triangular_lattice(L)
    for u, v in G.edges():
        G[u][v]["weight"] = rng.choice([-1, 1])

    config, log_prob = sampler(G, beta)
    exact_logZ = logZ(G, beta)
    energy = _ising_energy_weighted(G, config)

    expected = -beta * energy - exact_logZ
    np.testing.assert_allclose(log_prob, expected, rtol=1e-10)
