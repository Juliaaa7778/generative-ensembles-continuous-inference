"""Lattice creation and energy computation utilities."""

import networkx as nx
import numpy as np


def create_triangular_lattice(L):
    """Create an LxL triangular lattice as a NetworkX graph."""
    G = nx.grid_2d_graph(L, L)
    for i in range(L):
        for j in range(L):
            if i + 1 < L and j + 1 < L:
                G.add_edge((i, j), (i + 1, j + 1))
    return G


def ising_energy_square(config):
    """Compute energy of a spin configuration on a square lattice.

    Args:
        config: LxL numpy array of +/-1 spins

    Returns:
        Energy: -sum_{<i,j>} s_i * s_j (horizontal + vertical bonds)
    """
    horizontal = -np.sum(config[:, :-1] * config[:, 1:])
    vertical = -np.sum(config[:-1, :] * config[1:, :])
    return horizontal + vertical


def ising_energy_triangular(config):
    """Compute energy of a spin configuration on a triangular lattice.

    Args:
        config: LxL numpy array of +/-1 spins

    Returns:
        Energy: -sum_{<i,j>} s_i * s_j (horizontal + vertical + diagonal bonds)
    """
    horizontal = -np.sum(config[:, :-1] * config[:, 1:])
    vertical = -np.sum(config[:-1, :] * config[1:, :])
    diagonal = -np.sum(config[:-1, :-1] * config[1:, 1:])
    return horizontal + vertical + diagonal
