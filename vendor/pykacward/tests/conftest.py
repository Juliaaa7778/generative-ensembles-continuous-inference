"""Shared test fixtures and helpers."""

import networkx as nx
import numpy as np


def make_k4():
    """Create K4 (complete graph on 4 vertices) with mixed couplings for testing."""
    G = nx.complete_graph(4)
    couplings = {(0, 1): 1.0, (0, 2): -0.5, (0, 3): 0.7, (1, 2): 1.2, (1, 3): -0.3, (2, 3): 0.8}
    for (i, j), J in couplings.items():
        G[i][j]["weight"] = J
    return G


def brute_force_logZ(G, beta):
    """Compute log(Z) by brute-force enumeration of all spin configurations."""
    nodes = list(G.nodes())
    n = len(nodes)
    log_weights = []
    for bits in range(2**n):
        spins = {nodes[i]: 2 * ((bits >> i) & 1) - 1 for i in range(n)}
        E = 0.0
        for i, j in G.edges():
            E -= G[i][j]["weight"] * spins[i] * spins[j]
        log_weights.append(-beta * E)
    log_weights = np.array(log_weights)
    max_lw = log_weights.max()
    return float(max_lw + np.log(np.sum(np.exp(log_weights - max_lw))))


def brute_force_internal_energy(G, beta):
    """Compute <E> by brute-force enumeration of all spin configurations."""
    nodes = list(G.nodes())
    n = len(nodes)
    log_weights = []
    energies = []
    for bits in range(2**n):
        spins = {nodes[i]: 2 * ((bits >> i) & 1) - 1 for i in range(n)}
        E = 0.0
        for i, j in G.edges():
            E -= G[i][j]["weight"] * spins[i] * spins[j]
        log_weights.append(-beta * E)
        energies.append(E)
    log_weights = np.array(log_weights)
    energies = np.array(energies)
    max_lw = log_weights.max()
    weights = np.exp(log_weights - max_lw)
    Z = np.sum(weights)
    return float(np.sum(weights * energies) / Z)


# ---------------------------------------------------------------------------
# Graph construction helpers for general planar graph tests
# ---------------------------------------------------------------------------


def make_wheel(n, weight=1.0):
    """Create wheel graph W_n (n nodes: n-1 rim + 1 hub) with uniform weight."""
    G = nx.wheel_graph(n)
    for u, v in G.edges():
        G[u][v]["weight"] = weight
    return G


def make_octahedral(weight=1.0):
    """Create octahedral graph (6 nodes, 12 edges, regular degree-4)."""
    G = nx.octahedral_graph()
    for u, v in G.edges():
        G[u][v]["weight"] = weight
    return G


def make_cubical(weight=1.0):
    """Create cubical graph (8 nodes, 12 edges, 3D cube projection)."""
    G = nx.cubical_graph()
    for u, v in G.edges():
        G[u][v]["weight"] = weight
    return G


def make_cycle(n, weight=1.0):
    """Create cycle graph C_n with uniform weight."""
    G = nx.cycle_graph(n)
    for u, v in G.edges():
        G[u][v]["weight"] = weight
    return G


def make_ladder(n, weight=1.0):
    """Create ladder graph with n rungs (2n nodes, 3n-2 edges)."""
    G = nx.ladder_graph(n)
    for u, v in G.edges():
        G[u][v]["weight"] = weight
    return G


def make_circular_ladder(n, weight=1.0):
    """Create circular ladder graph with n rungs (2n nodes, 3n edges)."""
    G = nx.circular_ladder_graph(n)
    for u, v in G.edges():
        G[u][v]["weight"] = weight
    return G


def make_relabeled_grid(L, weight=1.0):
    """Create LxL grid with integer node labels (forces general planar code path)."""
    G = nx.grid_2d_graph(L, L)
    mapping = {node: i for i, node in enumerate(sorted(G.nodes()))}
    G = nx.relabel_nodes(G, mapping)
    for u, v in G.edges():
        G[u][v]["weight"] = weight
    return G


def make_random_planar(n, rng, num_extra_attempts=None):
    """Create a random connected planar graph on n nodes with Gaussian weights.

    Starts from a random tree (each new node attached to a random earlier node),
    then tries random non-adjacent pairs (default: 2n attempts) and keeps those
    that preserve planarity.
    """
    if num_extra_attempts is None:
        num_extra_attempts = 2 * n
    G = nx.Graph()
    G.add_node(0)
    for v in range(1, n):
        u = int(rng.integers(0, v))
        G.add_edge(u, v)
    for _ in range(num_extra_attempts):
        u, v = rng.choice(n, size=2, replace=False)
        u, v = int(u), int(v)
        if G.has_edge(u, v):
            continue
        G.add_edge(u, v)
        if not nx.check_planarity(G)[0]:
            G.remove_edge(u, v)
    for u, v in G.edges():
        G[u][v]["weight"] = float(rng.normal(0, 1))
    return G
