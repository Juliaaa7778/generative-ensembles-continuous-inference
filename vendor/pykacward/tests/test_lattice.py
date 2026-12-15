"""Tests for lattice creation and energy functions."""

import networkx as nx
import numpy as np

from pykacward import create_triangular_lattice, ising_energy_square, ising_energy_triangular


def test_create_triangular_lattice():
    L = 5
    G = create_triangular_lattice(L)

    assert G.number_of_nodes() == L * L
    # Square edges: 2*L*(L-1); diagonal edges: (L-1)*(L-1)
    square_edges = 2 * L * (L - 1)
    diag_edges = (L - 1) * (L - 1)
    assert G.number_of_edges() == square_edges + diag_edges


def test_ising_energy_square_all_up():
    L = 6
    config = np.ones((L, L), dtype=int)
    # Each bond contributes -1; 2*L*(L-1) bonds total
    expected = -2 * L * (L - 1)
    assert ising_energy_square(config) == expected


def test_ising_energy_square_checkered():
    L = 6
    config = np.ones((L, L), dtype=int)
    config[::2, 1::2] = -1
    config[1::2, ::2] = -1
    # Each bond connects +1 and -1, contributing +1
    expected = 2 * L * (L - 1)
    assert ising_energy_square(config) == expected


def test_ising_energy_triangular_all_up():
    L = 5
    config = np.ones((L, L), dtype=int)
    # Horizontal: L*(L-1), vertical: L*(L-1), diagonal: (L-1)*(L-1)
    n_bonds = 2 * L * (L - 1) + (L - 1) ** 2
    expected = -n_bonds
    assert ising_energy_triangular(config) == expected
