"""Tests for function logZ against known exact values."""

import networkx as nx
import numpy as np
import pytest
from conftest import brute_force_logZ, make_k4

from pykacward.partition_func import logZ


def test_logZ_L8():
    L, beta, expected_logZ = 8, 0.4, 54.44362552848793

    graph = nx.grid_2d_graph(L, L)
    for u, v in graph.edges():
        graph[u][v]["weight"] = 1
    result = logZ(graph, beta)
    np.testing.assert_allclose(result, expected_logZ, rtol=1e-10)


def test_logZ_relabeled_grid_L8():
    """Test logZ on a grid with relabeled (non-coordinate) nodes via planar_layout."""
    L, beta, expected_logZ = 8, 0.4, 54.44362552848793

    graph = nx.grid_2d_graph(L, L)
    for u, v in graph.edges():
        graph[u][v]["weight"] = 1
    mapping = {node: i for i, node in enumerate(graph.nodes())}
    relabeled = nx.relabel_nodes(graph, mapping)
    result = logZ(relabeled, beta)
    np.testing.assert_allclose(result, expected_logZ, rtol=1e-10)


def test_logZ_beta_zero():
    """At beta=0 all spins are independent: logZ = N*log(2)."""
    L = 8
    graph = nx.grid_2d_graph(L, L)
    for u, v in graph.edges():
        graph[u][v]["weight"] = 1
    result = logZ(graph, beta=0.0)
    expected = L * L * np.log(2.0)
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_logZ_nonplanar_raises():
    """Test that logZ raises ValueError for a non-planar graph."""
    # K3,3 is the classic non-planar graph
    graph = nx.complete_bipartite_graph(3, 3)
    for u, v in graph.edges():
        graph[u][v]["weight"] = 1
    with pytest.raises(ValueError, match="planar"):
        logZ(graph, beta=0.4)


def test_logZ_sparse_matrix_input():
    """Test that logZ accepts a scipy sparse matrix and gives same result as graph input."""
    L, beta = 8, 0.4

    graph = nx.grid_2d_graph(L, L)
    for u, v in graph.edges():
        graph[u][v]["weight"] = 1

    # Convert to integer-labeled graph, then to sparse adjacency matrix
    relabel_map = {n: i for i, n in enumerate(graph.nodes())}
    G_int = nx.relabel_nodes(graph, relabel_map)
    J = nx.to_scipy_sparse_array(G_int, weight="weight")

    expected = logZ(graph, beta)
    result = logZ(J, beta)
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_logZ_sparse_matrix_weighted():
    """Test sparse matrix input with non-uniform weights round-trips correctly."""
    L, beta = 8, 0.5

    graph = nx.grid_2d_graph(L, L)
    rng = np.random.default_rng(42)
    for u, v in graph.edges():
        graph[u][v]["weight"] = rng.standard_normal()

    relabel_map = {n: i for i, n in enumerate(graph.nodes())}
    G_int = nx.relabel_nodes(graph, relabel_map)
    J = nx.to_scipy_sparse_array(G_int, weight="weight")

    expected = logZ(graph, beta)
    result = logZ(J, beta)
    np.testing.assert_allclose(result, expected, rtol=1e-10)


def test_latticeising_logZ_matches_functional():
    """LatticeIsing(G).logZ(beta) should match the functional logZ(G, beta)."""
    L, beta = 8, 0.4
    graph = nx.grid_2d_graph(L, L)
    for u, v in graph.edges():
        graph[u][v]["weight"] = 1

    from pykacward._core import LatticeIsing

    expected = logZ(graph, beta)
    result = LatticeIsing(graph).logZ(beta)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("beta", [0.1, 0.5, 1.0, 2.0])
def test_logZ_k4_bruteforce(beta):
    """Kac-Ward logZ on K4 should match brute-force enumeration."""
    G = make_k4()
    kw = logZ(G, beta)
    bf = brute_force_logZ(G, beta)
    np.testing.assert_allclose(kw, bf, atol=1e-10)


def test_logZ_k4_beta_zero():
    """At beta=0, logZ = N*log(2) = 4*log(2)."""
    G = make_k4()
    expected = 4 * np.log(2)
    np.testing.assert_allclose(logZ(G, 0.0), expected, rtol=1e-10)
