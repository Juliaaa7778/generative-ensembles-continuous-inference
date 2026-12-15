"""Convenience function for sampling spin configurations.

For repeated sampling with the same graph, prefer creating a :class:`LatticeIsing`
or :class:`PlanarIsing` instance once and calling its :meth:`sample` method, to
avoid redundant B-matrix precomputation::

    from pykacward import LatticeIsing
    model = LatticeIsing(G)
    for _ in range(num_samples):
        config, log_p = model.sample(beta)
"""

import scipy.sparse

from pykacward._core import LatticeIsing, PlanarIsing
from pykacward._graph import _is_grid_graph


def sampler(G, beta, verbose=False):
    """Sample a spin configuration on any planar Ising graph.

    Implements exact autoregressive sampling via the Kac-Ward determinant formula.
    Automatically detects whether the graph is a lattice (coordinate node labels)
    or a general planar graph and uses the appropriate sampling strategy.

    This is a convenience wrapper that creates a new instance each call.
    If you need multiple samples from the same graph, construct
    :class:`LatticeIsing` or :class:`PlanarIsing` directly to reuse the
    precomputed data structures.

    Args:
        G: NetworkX graph with edge weights, or a scipy sparse matrix.
        beta: Inverse temperature
        verbose: If True, print timing breakdown of each step

    Returns:
        (config, log_probs): Spin configuration and log probability.
            For lattice graphs, config is an LxL numpy array.
            For general planar graphs, config is a {node: ±1} dict.
    """
    if not scipy.sparse.issparse(G):
        is_grid, _, _ = _is_grid_graph(G)
        if is_grid:
            return LatticeIsing(G, verbose=verbose).sample(beta)
    return PlanarIsing(G, verbose=verbose).sample(beta)
