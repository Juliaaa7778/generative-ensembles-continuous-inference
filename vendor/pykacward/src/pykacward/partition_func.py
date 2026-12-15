"""Convenience functions for computing the partition function and specific heat.

For repeated calls with the same graph, prefer creating a :class:`LatticeIsing`
or :class:`PlanarIsing` instance once and calling its methods, to avoid redundant
B-matrix precomputation::

    from pykacward import LatticeIsing
    model = LatticeIsing(G)
    for beta in betas:
        log_z = model.logZ(beta)
"""

import scipy.sparse

from pykacward._core import LatticeIsing, PlanarIsing
from pykacward._graph import _is_grid_graph


def _make_model(G, verbose=False):
    """Create the appropriate model instance for G."""
    if not scipy.sparse.issparse(G):
        is_grid, _, _ = _is_grid_graph(G)
        if is_grid:
            return LatticeIsing(G, verbose=verbose)
    return PlanarIsing(G, verbose=verbose)


def logZ(G, beta, verbose=False):
    """Compute log partition function for a planar Ising model.

    Automatically detects whether the graph is a lattice or general planar graph.

    This is a convenience wrapper that creates a new instance each call.
    If you need to evaluate multiple temperatures on the same graph, construct
    :class:`LatticeIsing` or :class:`PlanarIsing` directly to reuse the
    precomputed B matrix.

    Args:
        G: NetworkX graph with edge weights, or a scipy sparse matrix
            (COO, CSR, CSC, etc.) representing the weighted adjacency matrix.
        beta: Inverse temperature
        verbose: If True, print timing breakdown of each step

    Returns:
        log(Z): Log of the partition function
    """
    return _make_model(G, verbose).logZ(beta)


def internal_energy(G, beta, verbose=False):
    r"""Compute internal energy :math:`U = \langle E \rangle` for a planar Ising model.

    Uses exact analytical derivatives with sparse LU factorization.

    This is a convenience wrapper that creates a new instance each call.
    For repeated evaluations on the same graph, construct :class:`LatticeIsing`
    or :class:`PlanarIsing` directly.

    Args:
        G: NetworkX graph with edge weights, or a scipy sparse matrix.
        beta: Inverse temperature (scalar).
        verbose: If True, print timing breakdown of each step.

    Returns:
        Internal energy U (float).
    """
    return _make_model(G, verbose).internal_energy(beta)


def specific_heat(G, beta, verbose=False):
    r"""Compute specific heat :math:`C = \beta^2 \, \partial^2 \ln Z / \partial\beta^2`.

    Uses exact analytical derivatives with sparse LU factorization.

    This is a convenience wrapper that creates a new instance each call.
    For repeated evaluations on the same graph, construct :class:`LatticeIsing`
    or :class:`PlanarIsing` directly.

    Args:
        G: NetworkX graph with edge weights, or a scipy sparse matrix.
        beta: Inverse temperature (scalar).
        verbose: If True, print timing breakdown of each step.

    Returns:
        Specific heat C (float).
    """
    return _make_model(G, verbose).specific_heat(beta)
