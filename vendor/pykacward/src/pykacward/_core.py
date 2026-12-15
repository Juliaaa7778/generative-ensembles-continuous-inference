"""Core classes for exact sampling and partition function of planar Ising models."""

import time
from abc import ABC, abstractmethod

import networkx as nx
import numpy as np
import scipy
import scipy.sparse
import scipy.sparse.linalg

from pykacward._bmatrix import (
    BMatrixBuilder,
    _compute_log_ratio_fresh,
    _compute_log_ratio_incremental,
    _precompute_fresh_triples,
)
from pykacward._graph import _is_grid_graph, connected_search_ordering
from pykacward._math import logcosh, logsigmoid, sigmoid

# ---------------------------------------------------------------------------
# Module-level trace helpers for sparse LU-based trace computation
# ---------------------------------------------------------------------------


def _trace_inv_times_matrix(lu, M_csc, block_size=64):
    """Compute Tr(A^{-1} M) using a pre-computed SuperLU factorization.

    Loops over columns of M in blocks to balance memory and overhead.
    """
    n = M_csc.shape[1]
    trace = 0.0 + 0.0j
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        cols = np.arange(start, end)
        rhs = np.asfortranarray(M_csc[:, cols].toarray())
        solved = lu.solve(rhs)
        trace += solved[cols, np.arange(end - start)].sum()
    return trace


def _trace_inv_times_matrix_squared(lu, M_csc, block_size=64):
    """Compute Tr((A^{-1} M)^2) using a pre-computed SuperLU factorization.

    Loops over columns of M in blocks to balance memory and overhead.
    """
    n = M_csc.shape[1]
    trace = 0.0 + 0.0j
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        cols = np.arange(start, end)
        bsz = end - start
        rhs1 = np.asfortranarray(M_csc[:, cols].toarray())
        U = lu.solve(rhs1)
        B2 = M_csc @ U
        V = lu.solve(np.asfortranarray(B2))
        trace += V[cols, np.arange(bsz)].sum()
    return trace


class _PlanarIsingBase(ABC):
    """Abstract base class for planar Ising model computations.

    Provides shared logZ, internal_energy, and specific_heat implementations.
    Subclasses implement sample() via the template method pattern.
    """

    def __init__(self, G, pos_flat, verbose=False):
        """Initialize with a planar graph and node positions.

        Args:
            G: NetworkX graph with edge weights.
            pos_flat: np.ndarray of shape (N, 2) with node positions.
            verbose: If True, logZ prints timing breakdown.
        """
        self.G = G
        self.verbose = verbose

        # Node and edge metadata
        nodes_list = list(G.nodes())
        self.node_to_idx = {n: i for i, n in enumerate(nodes_list)}
        self.num_nodes = G.number_of_nodes()
        self.num_edges = G.number_of_edges()
        self.edges = list(G.edges())
        self.weights = np.array([G[i][j]["weight"] for i, j in self.edges])

        # Directed edge structures
        directed_edge_list = self.edges + [(j, i) for (i, j) in self.edges]
        self._directed_edge_dic = {edge: idx for idx, edge in enumerate(directed_edge_list)}
        self.directed_weights = np.concatenate([self.weights, self.weights])
        self._pos_flat = pos_flat

        # B matrix built lazily on first use
        self._B_coo = None

        # Lazy caches
        self._b_builder = None  # lazy init by _init_sampler()
        self._order = None  # lazy init by _init_sampler()

    def _build_B_matrix(self):
        """Build the non-backtracking B matrix (purely graph-structural, no beta dependence).

        Called lazily on first logZ() or specific_heat() call.
        """
        directed_edge_dic = self._directed_edge_dic
        pos_flat = self._pos_flat
        G = self.G

        rows = []
        cols = []
        src_ids = []
        dst_ids = []
        tgt_ids = []

        for i in G:
            i_nid = self.node_to_idx[i]
            for j in G.neighbors(i):
                j_nid = self.node_to_idx[j]
                src_edge = directed_edge_dic[(i, j)]
                for k in G.neighbors(j):
                    if k != i:
                        rows.append(src_edge)
                        cols.append(directed_edge_dic[(j, k)])
                        src_ids.append(i_nid)
                        dst_ids.append(j_nid)
                        tgt_ids.append(self.node_to_idx[k])

        rows = np.array(rows, dtype=np.int32)
        cols = np.array(cols, dtype=np.int32)
        k2j = pos_flat[dst_ids] - pos_flat[tgt_ids]
        j2i = pos_flat[src_ids] - pos_flat[dst_ids]
        angles = (np.arctan2(k2j[:, 1], k2j[:, 0]) - np.arctan2(j2i[:, 1], j2i[:, 0]) + np.pi) % (2.0 * np.pi) - np.pi
        data = np.exp(0.5j * angles)
        m = self.num_edges
        self._B_coo = scipy.sparse.coo_matrix((data, (rows, cols)), shape=(2 * m, 2 * m), dtype=np.complex128)

    def _factorize_A(self, beta):
        """Build A = I - B@D and return its sparse LU factorization.

        Args:
            beta: Inverse temperature.

        Returns:
            SuperLU factorization of A = I - B D.
        """
        m = self.num_edges
        D_data = np.tanh(self.directed_weights * beta)
        scaled = -self._B_coo.data * D_data[self._B_coo.col]
        diag = np.arange(2 * m)
        A = scipy.sparse.coo_matrix(
            (
                np.concatenate([scaled, np.ones(2 * m, dtype=np.complex128)]),
                (np.concatenate([self._B_coo.row, diag]), np.concatenate([self._B_coo.col, diag])),
            ),
            shape=(2 * m, 2 * m),
            dtype=np.complex128,
        ).tocsc()
        return scipy.sparse.linalg.splu(A)

    def _column_scale_B_csc(self, scale_data):
        """Return B @ diag(scale_data) as a CSC sparse matrix.

        Args:
            scale_data: 1D array of length 2*m with column scaling factors.

        Returns:
            CSC sparse matrix of shape (2*m, 2*m).
        """
        new_data = self._B_coo.data * scale_data[self._B_coo.col]
        m = self.num_edges
        return scipy.sparse.coo_matrix(
            (new_data, (self._B_coo.row, self._B_coo.col)), shape=(2 * m, 2 * m), dtype=np.complex128
        ).tocsc()

    def logZ(self, beta):
        """Compute log partition function at inverse temperature beta.

        Args:
            beta: Inverse temperature

        Returns:
            log(Z): Log of the partition function
        """
        t0 = time.time()

        # Lazy B matrix construction (only on first call)
        t_B = None
        if self._B_coo is None:
            self._build_B_matrix()
            t_B = time.time()

        result = self.num_nodes * np.log(2.0) + np.sum(logcosh(self.weights * beta))

        t_logcosh = time.time()

        lu = self._factorize_A(beta)

        t_lu = time.time()
        logdet = np.sum(np.log(np.abs(lu.U.diagonal())))

        result += 0.5 * logdet
        t_total = time.time()

        if self.verbose:
            print("Timing for logZ calculation:")
            if t_B is not None:
                print(f"  Build B matrix (first call):       {t_B - t0:.4f} s")
            print(f"  Compute logcosh sum:               {t_logcosh - (t_B or t0):.4f} s")
            print(f"  Build A + LU factorization:        {t_lu - t_logcosh:.4f} s")
            print(f"  Log-determinant from LU:           {t_total - t_lu:.4f} s")
            print(f"  Total:                             {t_total - t0:.4f} s")

        return float(np.real(result))

    def specific_heat(self, beta):
        r"""Compute specific heat :math:`C = \beta^2 \partial^2 \ln Z / \partial\beta^2`.

        Uses exact analytical derivatives with sparse LU factorization.

        Args:
            beta: Inverse temperature (scalar).

        Returns:
            Specific heat C (float).
        """
        if beta == 0.0:
            return 0.0

        t0 = time.time()

        if self._B_coo is None:
            self._build_B_matrix()

        m = self.num_edges
        tanh_bJ = np.tanh(self.weights * beta)
        sech2_bJ = 1.0 - tanh_bJ**2

        t_precomp = time.time()

        # Term 1: sum over undirected edges of J_ij^2 * sech^2(beta*J_ij)
        term1 = np.sum(self.weights**2 * sech2_bJ)

        # Directed versions of D' and D''
        Dprime_data = np.concatenate([self.weights * sech2_bJ, self.weights * sech2_bJ])
        Ddblprime_data = np.concatenate([-2 * self.weights**2 * tanh_bJ * sech2_bJ] * 2)

        M1_csc = self._column_scale_B_csc(Dprime_data)
        M2_csc = self._column_scale_B_csc(Ddblprime_data)

        t_build_M = time.time()

        lu = self._factorize_A(beta)

        t_lu = time.time()

        term2 = -0.5 * _trace_inv_times_matrix_squared(lu, M1_csc)
        term3 = -0.5 * _trace_inv_times_matrix(lu, M2_csc)

        t_trace = time.time()

        result = float(np.real(beta**2 * (term1 + term2 + term3)))

        if self.verbose:
            print(f"Timing for specific_heat(analytical, beta={beta:.4f}):")
            print(f"  Precompute tanh/sech2:              {t_precomp - t0:.4f} s")
            print(f"  Build M1, M2 (column-scale B):      {t_build_M - t_precomp:.4f} s")
            print(f"  LU factorization:                   {t_lu - t_build_M:.4f} s")
            print(f"  Trace computation:                  {t_trace - t_lu:.4f} s")
            print(f"  Total:                              {t_trace - t0:.4f} s")

        return result

    def internal_energy(self, beta):
        r"""Compute internal energy :math:`U = \langle E \rangle`.

        Uses exact analytical formula with sparse LU factorization.

        Args:
            beta: Inverse temperature (scalar).

        Returns:
            Internal energy U (float).
        """
        if beta == 0.0:
            return 0.0

        t0 = time.time()

        if self._B_coo is None:
            self._build_B_matrix()

        tanh_bJ = np.tanh(self.weights * beta)
        sech2_bJ = 1.0 - tanh_bJ**2

        t_precomp = time.time()

        # Term 1: -sum(J_ij * tanh(beta*J_ij)) over undirected edges
        term1 = -np.sum(self.weights * tanh_bJ)

        # D' = J * sech^2(beta*J) on directed edges
        Dprime_data = np.concatenate([self.weights * sech2_bJ, self.weights * sech2_bJ])
        M1_csc = self._column_scale_B_csc(Dprime_data)

        t_build_M = time.time()

        lu = self._factorize_A(beta)

        t_lu = time.time()

        term2 = 0.5 * _trace_inv_times_matrix(lu, M1_csc)

        t_trace = time.time()

        result = float(np.real(term1 + term2))

        if self.verbose:
            print(f"Timing for internal_energy(analytical, beta={beta:.4f}):")
            print(f"  Precompute tanh/sech2:              {t_precomp - t0:.4f} s")
            print(f"  Build M1 (column-scale B):          {t_build_M - t_precomp:.4f} s")
            print(f"  LU factorization:                   {t_lu - t_build_M:.4f} s")
            print(f"  Trace computation:                  {t_trace - t_lu:.4f} s")
            print(f"  Total:                              {t_trace - t0:.4f} s")

        return result

    @abstractmethod
    def _init_sampler(self):
        """Initialize _b_builder and _order for sampling. Called once on first sample()."""
        ...

    @abstractmethod
    def _compute_step_log_ratio(self, active_nodes, ghost_info, beta, logcosh_term, Dp_ghost, Dm_ghost):
        """Compute log ratio for the current sampling step.

        Subclasses access sampling state (active mask, base_tanh, ghost_nodes, etc.)
        from instance attributes populated by their _init_sampler and sample() loop.
        """
        ...

    @abstractmethod
    def _format_output(self, config, log_probs):
        """Format the sampling output."""
        ...

    def sample(self, beta):
        """Sample a spin configuration on the planar Ising graph.

        Implements exact autoregressive sampling via the Kac-Ward determinant formula.

        Args:
            beta: Inverse temperature

        Returns:
            (config, log_probs): Spin configuration and log probability.
        """
        t0 = time.time()

        t_init = None
        if self._b_builder is None:
            self._init_sampler()
            t_init = time.time()

        order = self._order
        N = len(order)
        G = self.G
        b_builder = self._b_builder

        config = {node: 0 for node in G.nodes}
        log_probs = 0.0
        frozen = set()
        boundary = set()

        active_nodes = set(G.nodes())
        self._active = np.ones(b_builder.n_de_base, dtype=bool)

        # Precompute base tanh values (beta-dependent, computed once)
        base_de_list = b_builder.base_directed_edges
        base_weights = np.array([G[u][v]["weight"] for (u, v) in base_de_list])
        self._base_tanh = np.tanh(base_weights * beta).astype(np.complex128)

        t_precompute = time.time()
        t_log_ratio_total = 0.0

        for idx, v in enumerate(order):
            is_last = idx == N - 1

            if is_last:
                xi_ii = 0.0
                for nbr in G.neighbors(v):
                    if config[nbr] != 0:
                        xi_ii += beta * G[v][nbr]["weight"] * config[nbr]
                logit = 2 * xi_ii
                pp = sigmoid(logit)
            else:
                active_nodes.discard(v)
                self._active[b_builder.get_node_de_indices(v)] = False
                boundary.discard(v)

                process_nodes = set(boundary)
                for nbr in G.neighbors(v):
                    if nbr not in frozen and nbr in active_nodes:
                        process_nodes.add(nbr)

                ghost_info = {}
                for m in process_nodes:
                    h_m = 0.0
                    for nbr in G.neighbors(m):
                        if nbr in frozen:
                            h_m += beta * G[nbr][m]["weight"] * config[nbr]
                    J_vm = beta * G[v][m]["weight"] if G.has_edge(v, m) else 0.0
                    w_plus = h_m + J_vm
                    if J_vm != 0.0 or h_m != 0.0:
                        ghost_info[m] = (w_plus, J_vm)

                xi_ii = 0.0
                for nbr in G.neighbors(v):
                    if config[nbr] != 0:
                        xi_ii += beta * G[v][nbr]["weight"] * config[nbr]

                ghost_nodes = sorted(ghost_info.keys())
                n_ghost = len(ghost_nodes)

                logcosh_term = 0.0
                Dp_ghost = np.empty(2 * n_ghost, dtype=np.complex128)
                Dm_ghost = np.empty(2 * n_ghost, dtype=np.complex128)

                for i, m in enumerate(ghost_nodes):
                    w_plus, J_vm = ghost_info[m]
                    w_minus = w_plus - 2 * J_vm
                    t_plus = np.tanh(w_plus)
                    t_minus = np.tanh(w_minus)
                    Dp_ghost[2 * i] = Dp_ghost[2 * i + 1] = t_plus
                    Dm_ghost[2 * i] = Dm_ghost[2 * i + 1] = t_minus
                    logcosh_term += logcosh(w_plus) - logcosh(w_minus)

                t_lr0 = time.time()
                log_ratio = self._compute_step_log_ratio(
                    active_nodes, ghost_info, beta, logcosh_term, Dp_ghost, Dm_ghost
                )
                t_log_ratio_total += time.time() - t_lr0
                logit = 2 * xi_ii + log_ratio
                pp = sigmoid(logit)

            if np.random.rand() < pp:
                s_v = 1
            else:
                s_v = -1
            log_probs += logsigmoid(logit) if s_v == 1 else logsigmoid(-logit)
            config[v] = s_v
            frozen.add(v)

            for nbr in G.neighbors(v):
                if nbr not in frozen and nbr in active_nodes:
                    boundary.add(nbr)

        t_total = time.time()

        if self.verbose:
            print("Timing for sampling:")
            if t_init is not None:
                print(f"  Init sampler (first call):        {t_init - t0:.4f} s")
            print(f"  Precompute base_tanh:             {t_precompute - (t_init or t0):.4f} s")
            print(f"  Main sampling loop:               {t_total - t_precompute:.4f} s")
            print(f"    _compute_step_log_ratio:        {t_log_ratio_total:.4f} s")
            print(f"  Total:                            {t_total - t0:.4f} s")

        return self._format_output(config, log_probs)


class LatticeIsing(_PlanarIsingBase):
    """Exact sampler and partition function for 2D lattice Ising models via the Kac-Ward method.

    Supports square, triangular, and other 2D lattice graphs where nodes
    are (x, y) coordinate tuples forming a rectangular grid. Uses raster-scan
    ordering and incremental B matrix construction for efficiency.

    **Sampling strategy (incremental):**
    The ghost spin position is precomputed once (outside the grid bounding box)
    and the B matrix is updated incrementally via ``BMatrixBuilder.build_B_from_mask``.
    This works because axis-aligned grids always keep the ghost in the outer face,
    so precomputed turning angles remain valid as nodes are removed.

    Args:
        G: NetworkX graph with (int, int) coordinate nodes and edge weights.
        verbose: If True, logZ prints timing breakdown.
    """

    def __init__(self, G, verbose=False):
        is_grid, Lx, Ly = _is_grid_graph(G)
        if not is_grid:
            raise ValueError(
                "LatticeIsing requires a rectangular grid with (int, int) node labels. "
                "Use PlanarIsing for general planar graphs."
            )

        nodes_list = list(G.nodes())
        pos_flat = np.array(nodes_list, dtype=np.float64)

        super().__init__(G, pos_flat, verbose=verbose)

        self._Lx = Lx
        self._Ly = Ly

    def _init_sampler(self):
        self._b_builder = BMatrixBuilder(self.G)
        self._order = [(i, j) for i in range(self._Lx) for j in range(self._Ly) if (i, j) in self.G.nodes]

    def _compute_step_log_ratio(self, active_nodes, ghost_info, beta, logcosh_term, Dp_ghost, Dm_ghost):
        ghost_nodes = sorted(ghost_info.keys()) if ghost_info else None
        B, _, _ = self._b_builder.build_B_from_mask(self._active, ghost_nodes)
        Dp_base = self._base_tanh[self._active]
        return _compute_log_ratio_incremental(B, Dp_base, Dp_ghost, Dm_ghost, logcosh_term)

    def _format_output(self, config, log_probs):
        Lx, Ly = self._Lx, self._Ly
        config_array = np.zeros((Lx, Ly), dtype=int)
        for (i, j), val in config.items():
            config_array[i, j] = val
        return config_array, log_probs

    def sample(self, beta):
        """Sample a spin configuration on the lattice.

        Args:
            beta: Inverse temperature

        Returns:
            (config_array, log_probs): LxL spin array and log probability.
        """
        return super().sample(beta)


class PlanarIsing(_PlanarIsingBase):
    """Exact sampler and partition function for general planar Ising models via the Kac-Ward method.

    Supports arbitrary *connected* planar graphs (disconnected inputs raise;
    construct one ``PlanarIsing`` per component and combine them independently).
    Node positions come from coordinate tuple labels when available, otherwise
    from a ``planar_layout`` of the full graph.

    **Sampling order (connected search ordering):**
    Spins are visited in BFS discovery order from an arbitrary root
    (:func:`connected_search_ordering`). Every prefix of this order induces a
    connected subgraph — the precondition (paper App. A) for the exact
    autoregressive conditionals.

    **Sampling strategy (per-step layout):**
    Unlike ``LatticeIsing``, which precomputes ghost spin angles once, this class
    calls :func:`_compute_log_ratio_fresh` at every step, which computes a fresh
    ``planar_layout`` of the current subgraph with ghost edges. This is necessary
    because removing nodes from an arbitrary planar graph can change the outer
    face, so the ghost node must be re-placed to maintain a valid planar
    embedding — the per-step layout *is* the correctness guarantee. Speed comes
    from vectorization around it: every possible directed-edge triple (including
    ghost triples) is enumerated once at init (``_precompute_fresh_triples``)
    over a stable index space, so each step only recomputes turning-angle values
    from the fresh layout and selects the active triples by boolean masking —
    no per-step Python loop over edges. A graph containing a node labeled
    ``GHOST`` (the internal ghost sentinel) is rejected at init.

    Args:
        G: NetworkX graph with edge weights, or a scipy sparse matrix
            representing the weighted adjacency matrix.
        verbose: If True, logZ prints timing breakdown.
    """

    def __init__(self, G, verbose=False):
        if scipy.sparse.issparse(G):
            G = nx.from_scipy_sparse_array(G)

        if not nx.is_connected(G):
            raise ValueError(
                f"PlanarIsing requires a connected graph; the input has "
                f"{nx.number_connected_components(G)} connected components. "
                "Construct one PlanarIsing per component and combine them independently."
            )

        # Position extraction: try coordinate tuples, fall back to planar layout
        nodes_list = list(G.nodes())
        try:
            pos_flat = np.array(nodes_list, dtype=np.float64)
            if pos_flat.ndim != 2 or pos_flat.shape[1] != 2:
                raise ValueError
        except (ValueError, TypeError):
            is_planar, _ = nx.check_planarity(G)
            if not is_planar:
                raise ValueError("Graph must be planar for Kac-Ward method")
            layout = nx.planar_layout(G)
            pos_flat = np.array([layout[n] for n in nodes_list], dtype=np.float64)

        super().__init__(G, pos_flat, verbose=verbose)

    def _init_sampler(self):
        layout = nx.planar_layout(self.G)
        # BMatrixBuilder is used only for metadata (base_directed_edges,
        # get_node_de_indices) needed by the base class sample() loop.
        # The planar_layout passed here is NOT used for turning angles during
        # sampling — _compute_step_log_ratio calls _compute_log_ratio_fresh,
        # which builds a fresh planar_layout at every step to maintain a valid
        # embedding as nodes are removed.
        self._b_builder = BMatrixBuilder(self.G, pos=layout)
        self._order = connected_search_ordering(self.G)
        # Static triple index arrays for the vectorized fresh-path B construction.
        # This also raises on a real node colliding with the GHOST sentinel.
        self._fresh_pre = _precompute_fresh_triples(self.G, self.node_to_idx, self._b_builder.base_directed_edges)

    def _compute_step_log_ratio(self, active_nodes, ghost_info, beta, logcosh_term, Dp_ghost, Dm_ghost):
        return _compute_log_ratio_fresh(self._fresh_pre, self._active, self._base_tanh, ghost_info)

    def _format_output(self, config, log_probs):
        return config, log_probs

    def sample(self, beta):
        """Sample a spin configuration on the planar graph.

        Args:
            beta: Inverse temperature

        Returns:
            (config, log_probs): Dict mapping node to spin (+/-1) and log probability.
        """
        return super().sample(beta)
