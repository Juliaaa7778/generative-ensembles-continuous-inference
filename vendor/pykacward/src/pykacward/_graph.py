"""Planar graph algorithms: connected search ordering and grid detection."""

import networkx as nx
import numpy as np


def connected_search_ordering(G, traversal="bfs"):
    """Compute a connected search ordering of G from an arbitrary root.

    Returns nodes in BFS (or DFS) search-tree discovery order, root first.
    Because every node's search-tree parent appears earlier in the order,
    every prefix of the returned list induces a connected subgraph of G —
    the precondition (paper App. A) for exact autoregressive sampling.

    Args:
        G: NetworkX graph (must be connected for the ordering to cover all nodes).
        traversal: "bfs" (default) or "dfs".

    Returns:
        list of nodes in connected search order.
    """
    nodes = list(G.nodes())
    if not nodes:
        return []
    root = nodes[0]
    if traversal == "bfs":
        edges = nx.bfs_edges(G, root)
    elif traversal == "dfs":
        edges = nx.dfs_edges(G, root)
    else:
        raise ValueError(f"Unknown traversal {traversal!r}; expected 'bfs' or 'dfs'")
    order = [root, *(v for _, v in edges)]
    if len(order) != G.number_of_nodes():
        raise ValueError("connected_search_ordering requires a connected graph")
    return order


def _is_grid_graph(G):
    """Check if G is a rectangular grid with (int, int) node labels."""
    nodes = list(G.nodes())
    if not nodes:
        return False, 0, 0
    if not all(
        isinstance(n, tuple) and len(n) == 2 and all(isinstance(x, (int, np.integer)) for x in n) for n in nodes
    ):
        return False, 0, 0
    xs = sorted(set(n[0] for n in nodes))
    ys = sorted(set(n[1] for n in nodes))
    Lx, Ly = len(xs), len(ys)
    if len(nodes) != Lx * Ly:
        return False, 0, 0
    if set(nodes) == {(x, y) for x in xs for y in ys}:
        return True, Lx, Ly
    return False, 0, 0
