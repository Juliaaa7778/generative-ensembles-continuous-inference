"""Non-backtracking matrix construction and determinant computation for the Kac-Ward method."""

import itertools

import networkx as nx
import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from pykacward._math import logcosh

GHOST = (-1, -1)
"""Sentinel node label used as the ghost (boundary auxiliary) spin.

In the Kac-Ward autoregressive sampler, the ghost spin acts as a boundary
auxiliary node that connects to all boundary/fresh nodes at each sampling step.
Its geometric position (for angle computation) depends on the class:

- **LatticeIsing (grid graphs):** The ghost is placed once at a fixed position
  outside the grid bounding box, precomputed in ``BMatrixBuilder.__init__``.
  This works because axis-aligned grids always keep the ghost in the outer face.

- **PlanarIsing (general planar graphs):** The ghost is re-placed at every
  sampling step by the fresh ``planar_layout`` computed in
  ``_compute_log_ratio_fresh``, keeping it in the outer face of the current
  subgraph. This is necessary because removing nodes during sampling changes
  the outer face of an arbitrary planar graph.

A real input node labeled ``(-1, -1)`` collides with this sentinel and is
rejected with a ``ValueError`` (see ``_precompute_fresh_triples``).
"""


class BMatrixBuilder:
    """Precomputed static structure for assembling the non-backtracking matrix B.

    At init, all base-to-base transition phases and ghost-transition phases are
    computed once for a *fixed* ghost position outside the bounding box of the
    node layout. ``build_B_from_mask`` then assembles the per-step B matrix of
    the active subgraph by boolean masking of the cached COO arrays — the
    incremental path used by ``LatticeIsing``, valid because grid subgraphs
    always keep the fixed ghost in the outer face.

    ``PlanarIsing`` uses this class only for metadata (``base_directed_edges``,
    ``get_node_de_indices``); its per-step B comes from the fresh-layout path
    (``_precompute_fresh_triples`` / ``_compute_log_ratio_fresh``), whose
    turning angles depend on a per-step embedding and therefore cannot be
    cached here.

    Args:
        G0: NetworkX graph with edge weights.
        pos: Optional dict of node positions; inferred from (x, y) node labels
            or a ``planar_layout`` when omitted.
    """

    def __init__(self, G0, pos=None):
        self.G0 = G0
        self.nodes = list(G0.nodes())
        self.N = len(self.nodes)

        # Positions: use provided dict, extract from node labels, or planar layout
        if pos is not None:
            self.pos = {n: np.array(pos[n], dtype=np.float64) for n in self.nodes}
        else:
            try:
                self.pos = {}
                for n in self.nodes:
                    p = np.array(n, dtype=np.float64)
                    if p.shape != (2,):
                        raise ValueError
                    self.pos[n] = p
            except (ValueError, TypeError):
                layout = nx.planar_layout(G0)
                self.pos = {n: np.array(layout[n], dtype=np.float64) for n in self.nodes}

        # Ghost node: outside bounding box of all positions
        all_pos = np.array([self.pos[n] for n in self.nodes])
        min_xy = all_pos.min(axis=0)
        max_xy = all_pos.max(axis=0)
        D = max(max_xy[0] - min_xy[0], max_xy[1] - min_xy[1], 1.0)
        self.pos_ancilla = np.array([min_xy[0] - 2 * D, min_xy[1] - 2 * D])

        # Precompute base edges (static)
        self.base_edges = list(G0.edges())
        self.base_directed_edges = [(i, j) for (i, j) in self.base_edges] + [(j, i) for (i, j) in self.base_edges]

        # Precompute base-to-base transitions
        self._precompute_base_transitions()

    def _precompute_base_transitions(self):
        """Precompute all base-to-base B entries (static part), vectorized."""
        nodes_list = self.nodes
        node_to_idx = {n: i for i, n in enumerate(nodes_list)}
        pos_flat = np.array([self.pos[n] for n in nodes_list], dtype=np.float64)  # (N, 2)

        # Collect all non-backtracking triples (indices only)
        src_eds = []
        tgt_eds = []
        src_nids = []
        dst_nids = []
        tgt_nids = []

        for src, dst in self.base_directed_edges:
            for k in self.G0.neighbors(dst):
                if k != src:
                    src_eds.append((src, dst))
                    tgt_eds.append((dst, k))
                    src_nids.append(node_to_idx[src])
                    dst_nids.append(node_to_idx[dst])
                    tgt_nids.append(node_to_idx[k])

        # Vectorized angle and phase computation
        k2j = pos_flat[dst_nids] - pos_flat[tgt_nids]
        j2i = pos_flat[src_nids] - pos_flat[dst_nids]
        angles = (np.arctan2(k2j[:, 1], k2j[:, 0]) - np.arctan2(j2i[:, 1], j2i[:, 0]) + np.pi) % (2.0 * np.pi) - np.pi
        values = np.exp(0.5j * angles)

        self.base_transitions = {edge: [] for edge in self.base_directed_edges}
        for i in range(len(src_eds)):
            self.base_transitions[src_eds[i]].append((tgt_eds[i], values[i]))

        # Precompute COO arrays and node mappings for incremental B construction
        self._precompute_base_coo()
        self._precompute_node_de_map()
        self._precompute_ghost_transitions()

    def _precompute_base_coo(self):
        """Convert base_transitions to flat COO arrays for fast boolean masking."""
        base_de_dic = {edge: idx for idx, edge in enumerate(self.base_directed_edges)}
        rows, cols, data = [], [], []
        for (src, dst), transitions in self.base_transitions.items():
            si = base_de_dic[(src, dst)]
            for tgt_e, val in transitions:
                rows.append(si)
                cols.append(base_de_dic[tgt_e])
                data.append(val)

        self._B0_rows = np.array(rows, dtype=np.int32)
        self._B0_cols = np.array(cols, dtype=np.int32)
        self._B0_data = np.array(data, dtype=np.complex128)
        self.n_de_base = len(self.base_directed_edges)

    def _precompute_node_de_map(self):
        """Map each node to indices of its incident directed edges."""
        base_de_dic = {edge: idx for idx, edge in enumerate(self.base_directed_edges)}
        self._node_de_indices = {}
        for node in self.G0.nodes():
            indices = set()
            for nbr in self.G0.neighbors(node):
                fwd = (node, nbr)
                bwd = (nbr, node)
                if fwd in base_de_dic:
                    indices.add(base_de_dic[fwd])
                if bwd in base_de_dic:
                    indices.add(base_de_dic[bwd])
            self._node_de_indices[node] = np.array(sorted(indices), dtype=np.int32)

    def _precompute_ghost_transitions(self):
        """Precompute phase values for ghost transitions (ghost position is fixed)."""
        base_de_dic = {edge: idx for idx, edge in enumerate(self.base_directed_edges)}
        pos = self.pos
        p_ghost = self.pos_ancilla

        # _ghost_phase_in[m][src] = phase for transition (src->m) -> (m->GHOST)
        self._ghost_phase_in = {}
        # _ghost_phase_in_de[m] = [(src_de_idx, phase), ...]
        self._ghost_phase_in_de = {}

        # _ghost_phase_out[m][k] = phase for transition (GHOST->m) -> (m->k)
        self._ghost_phase_out = {}
        # _ghost_phase_out_de[m] = [(tgt_de_idx, phase), ...]
        self._ghost_phase_out_de = {}

        for m in self.G0.nodes():
            p_m = pos[m]

            # Type 1: base edge (src->m) -> ghost edge (m->GHOST)
            # Convention: k2j = pos[dst]-pos[tgt], j2i = pos[src]-pos[dst]
            # Here src=src, dst=m, tgt=GHOST
            phase_in = {}
            phase_in_de = []
            for src in self.G0.neighbors(m):
                if (src, m) in base_de_dic:
                    p_src = pos[src]
                    k2j = p_m - p_ghost  # pos[dst=m] - pos[tgt=GHOST]
                    j2i = p_src - p_m  # pos[src] - pos[dst=m]
                    angle = (np.arctan2(k2j[1], k2j[0]) - np.arctan2(j2i[1], j2i[0]) + np.pi) % (2.0 * np.pi) - np.pi
                    phase = np.exp(0.5j * angle)
                    phase_in[src] = phase
                    phase_in_de.append((base_de_dic[(src, m)], phase))
            self._ghost_phase_in[m] = phase_in
            self._ghost_phase_in_de[m] = phase_in_de

            # Type 2: ghost edge (GHOST->m) -> base edge (m->k)
            # Here src=GHOST, dst=m, tgt=k
            phase_out = {}
            phase_out_de = []
            for k in self.G0.neighbors(m):
                if (m, k) in base_de_dic:
                    p_k = pos[k]
                    k2j = p_m - p_k  # pos[dst=m] - pos[tgt=k]
                    j2i = p_ghost - p_m  # pos[src=GHOST] - pos[dst=m]
                    angle = (np.arctan2(k2j[1], k2j[0]) - np.arctan2(j2i[1], j2i[0]) + np.pi) % (2.0 * np.pi) - np.pi
                    phase = np.exp(0.5j * angle)
                    phase_out[k] = phase
                    phase_out_de.append((base_de_dic[(m, k)], phase))
            self._ghost_phase_out[m] = phase_out
            self._ghost_phase_out_de[m] = phase_out_de

    def get_node_de_indices(self, node):
        """Return array of directed edge indices associated with node."""
        return self._node_de_indices.get(node, np.array([], dtype=np.int32))

    def build_B_from_mask(self, active_mask, ghost_nodes):
        """Build B matrix incrementally from active edge mask and ghost configuration.

        Args:
            active_mask: bool array of length n_de_base. True = edge present.
            ghost_nodes: sorted list of boundary nodes with ghost edges, or None.

        Returns:
            B: sparse CSC matrix
            n_active: number of active base directed edges
            ghost_de_map: {(GHOST,m): idx, (m,GHOST): idx} for D indexing
        """
        # Step 1: Mask and remap base COO entries
        entry_mask = active_mask[self._B0_rows] & active_mask[self._B0_cols]
        n_active = int(np.sum(active_mask))

        # Contiguous index remapping
        remap = np.full(self.n_de_base, -1, dtype=np.int32)
        remap[active_mask] = np.arange(n_active, dtype=np.int32)

        base_rows = remap[self._B0_rows[entry_mask]]
        base_cols = remap[self._B0_cols[entry_mask]]
        base_data = self._B0_data[entry_mask]

        if ghost_nodes is None or len(ghost_nodes) == 0:
            n_total = n_active
            B = sp.coo_matrix((base_data, (base_rows, base_cols)), shape=(n_total, n_total), dtype=np.complex128)
            return B.tocsc(), n_active, {}

        # Step 2: Add ghost directed edges (contiguous after base)
        n_ghost = len(ghost_nodes)
        ghost_de_map = {}
        for i, m in enumerate(ghost_nodes):
            ghost_de_map[(GHOST, m)] = n_active + 2 * i
            ghost_de_map[(m, GHOST)] = n_active + 2 * i + 1

        g_rows, g_cols, g_data = [], [], []

        # Type 1: base edge (src->m) -> ghost edge (m->GHOST)
        for m in ghost_nodes:
            tgt_idx = ghost_de_map[(m, GHOST)]
            for src_de_idx, phase in self._ghost_phase_in_de.get(m, []):
                if active_mask[src_de_idx]:
                    g_rows.append(remap[src_de_idx])
                    g_cols.append(tgt_idx)
                    g_data.append(phase)

        # Type 2: ghost edge (GHOST->m) -> base edge (m->k)
        for m in ghost_nodes:
            src_idx = ghost_de_map[(GHOST, m)]
            for tgt_de_idx, phase in self._ghost_phase_out_de.get(m, []):
                if active_mask[tgt_de_idx]:
                    g_rows.append(src_idx)
                    g_cols.append(remap[tgt_de_idx])
                    g_data.append(phase)

        # Type 3: ghost edge (m->GHOST) -> ghost edge (GHOST->k), m != k
        if n_ghost > 1:
            pos_arr = np.array([self.pos[m] for m in ghost_nodes])
            p_ghost = self.pos_ancilla
            for i, m in enumerate(ghost_nodes):
                for j, k in enumerate(ghost_nodes):
                    if i != j:
                        # Transition (m, GHOST) -> (GHOST, k)
                        # src=m, dst=GHOST, tgt=k
                        # k2j = pos[dst=GHOST] - pos[tgt=k], j2i = pos[src=m] - pos[dst=GHOST]
                        k2j = p_ghost - pos_arr[j]  # pos[GHOST] - pos[k]
                        j2i = pos_arr[i] - p_ghost  # pos[m] - pos[GHOST]
                        angle = (np.arctan2(k2j[1], k2j[0]) - np.arctan2(j2i[1], j2i[0]) + np.pi) % (
                            2.0 * np.pi
                        ) - np.pi
                        phase = np.exp(0.5j * angle)
                        g_rows.append(ghost_de_map[(m, GHOST)])
                        g_cols.append(ghost_de_map[(GHOST, k)])
                        g_data.append(phase)

        all_rows = np.concatenate([base_rows, np.array(g_rows, dtype=np.int32)])
        all_cols = np.concatenate([base_cols, np.array(g_cols, dtype=np.int32)])
        all_data = np.concatenate([base_data, np.array(g_data, dtype=np.complex128)])

        n_total = n_active + 2 * n_ghost
        B = sp.coo_matrix((all_data, (all_rows, all_cols)), shape=(n_total, n_total), dtype=np.complex128)
        return B.tocsc(), n_active, ghost_de_map


def factorize_UV(B, D1_data, D2_data):
    """
    Factorizes B(D1 - D2) = U V^T, where:
      - B is an n x n sparse matrix.
      - D1_data and D2_data are length-n arrays of diagonal entries.
    Returns dense U (n x k) and dense V (n x k) since k is small.
    """
    delta = D1_data - D2_data
    idx = np.nonzero(delta)[0]
    if len(idx) == 0:
        n = B.shape[0]
        return np.zeros((n, 0), dtype=np.complex128), np.zeros((n, 0), dtype=np.complex128)

    # U = B[:, idx] column-scaled by delta[idx] (dense, thin matrix)
    B_sub = B[:, idx].toarray()  # n x k dense, k is small
    U = B_sub * delta[idx]  # broadcast multiply

    # V is a selector matrix: V[idx[j], j] = 1
    n = B.shape[0]
    V = np.zeros((n, len(idx)), dtype=np.complex128)
    V[idx, np.arange(len(idx))] = 1.0

    return U, V


def compute_VtAinvU(A, U, V):
    """
    Computes V^T A^{-1} U by solving A x = U using direct solve.
    U and V are dense (n x k) arrays with k small.
    """
    try:
        lu_A = spla.splu(A)
        X = lu_A.solve(U)
    except RuntimeError as e:
        import warnings

        warnings.warn(f"sparse LU failed: {e}, falling back to dense solve")
        A_dense = A.toarray()
        X = scipy.linalg.solve(A_dense, U, assume_a="gen")

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = V.T @ X

    if np.any(~np.isfinite(result)):
        import warnings

        warnings.warn("Non-finite values detected in V^T A^{-1} U, attempting regularization")
        A_reg = A + 1e-12 * sp.eye(A.shape[0], dtype=np.complex128, format="csc")
        try:
            lu_A = spla.splu(A_reg)
            X = lu_A.solve(U)
        except RuntimeError:
            A_dense = A_reg.toarray()
            X = scipy.linalg.solve(A_dense, U, assume_a="gen")
        result = V.T @ X

    return result


def _compute_log_ratio_incremental(B, Dp_base, Dp_ghost, Dm_ghost, logcosh_term):
    """Compute log ratio using pre-built B and D arrays (no graph construction).

    Args:
        B: Pre-built sparse B matrix from build_B_from_mask().
        Dp_base: tanh values for active base directed edges.
        Dp_ghost: tanh values for ghost edges under G_p config (flat, 2 per ghost node).
        Dm_ghost: tanh values for ghost edges under G_m config (flat, 2 per ghost node).
        logcosh_term: Precomputed logcosh difference.

    Returns:
        log_ratio: float
    """
    n = B.shape[0]

    # Build full D arrays: base + ghost
    if len(Dp_ghost) > 0:
        Dp_data = np.concatenate([Dp_base, Dp_ghost])
        Dm_ghost_full = Dm_ghost.copy()
    else:
        Dp_data = Dp_base.copy()
        Dm_ghost_full = np.array([], dtype=np.complex128)

    Dm_data = Dp_data.copy()
    # Patch ghost entries with minus values
    if len(Dm_ghost_full) > 0:
        n_base = len(Dp_base)
        Dm_data[n_base : n_base + len(Dm_ghost_full)] = Dm_ghost_full

    # A = I - B@Dm, column-scaled
    B_coo = B.tocoo()
    scaled = -B_coo.data * Dm_data[B_coo.col]
    diag = np.arange(n)
    A = sp.coo_matrix(
        (
            np.concatenate([scaled, np.ones(n, dtype=np.complex128)]),
            (np.concatenate([B_coo.row, diag]), np.concatenate([B_coo.col, diag])),
        ),
        shape=(n, n),
        dtype=np.complex128,
    ).tocsc()

    U, V = factorize_UV(B, Dm_data, Dp_data)
    result = compute_VtAinvU(A, U, V)
    I_plus_VtAinvU = result + np.eye(result.shape[0])
    sign, logabsdet = np.linalg.slogdet(I_plus_VtAinvU)
    logdet = logabsdet + np.log(sign) if np.iscomplexobj(sign) else logabsdet + np.log(np.abs(sign))
    logdet = np.real(logdet)

    return logcosh_term + 0.5 * logdet


class _FreshTriples:
    """Static index arrays for the vectorized fresh-path B construction (``PlanarIsing``).

    All possible non-backtracking triples of the ghost-edge graph — including triples
    that involve ghost edges — are enumerated once at sampler init over a stable index
    space, so that per sampling step only the turning-angle *values* must be recomputed
    (from the fresh ``planar_layout``), with boolean masking selecting the active triples.

    Also holds ``base_pairs`` — the undirected base edges as an ``(M, 2)`` integer
    node-index array — from which the per-step ghost-edge graph is assembled by
    boolean masking plus ghost edges (no per-step Python loop over ``G.edges()``).

    Stable index spaces (identical at every sampling step):

    - Node indices: real nodes ``0..N-1`` in ``G.nodes()`` order; GHOST gets index ``N``.
    - Directed-edge indices: the ``2M`` base directed edges of ``G`` keep the
      ``BMatrixBuilder.base_directed_edges`` order (``0..2M-1``); ghost edges get
      ``(GHOST, m) -> 2M + 2*idx(m)`` and ``(m, GHOST) -> 2M + 2*idx(m) + 1``.
    """

    def __init__(self, rows, cols, src_ids, dst_ids, tgt_ids, node_to_idx, n_base_de, N, base_pairs):
        self.rows = rows
        self.cols = cols
        self.src_ids = src_ids
        self.dst_ids = dst_ids
        self.tgt_ids = tgt_ids
        self.node_to_idx = node_to_idx
        self.n_base_de = n_base_de
        self.N = N
        self.base_pairs = base_pairs


def _precompute_fresh_triples(G, node_to_idx, base_directed_edges):
    """Enumerate every possible non-backtracking triple of the ghost-edge graph once.

    Triples involving ghost edges must be included because any node can become a
    boundary (ghost-connected) node at some sampling step. Per step, the active subset
    is selected by masking both the row and the column directed edge; see
    ``_compute_log_ratio_fresh``.

    Args:
        G: Original Ising graph.
        node_to_idx: Mapping from real node label to index ``0..N-1``.
        base_directed_edges: Directed-edge list defining the stable base index order
            (``BMatrixBuilder.base_directed_edges``).

    Returns:
        A ``_FreshTriples`` instance.

    Raises:
        ValueError: If G contains a node labeled GHOST, which would silently
            merge the auxiliary ghost spin with a real node in the ghost-edge graph.
    """
    if GHOST in G:
        raise ValueError(
            f"Graph contains a node labeled {GHOST!r}, which collides with the internal "
            "GHOST sentinel used as the auxiliary ghost spin during sampling. "
            "Relabel the nodes (e.g., shift coordinate labels) and retry."
        )

    N = G.number_of_nodes()
    n_base = len(base_directed_edges)
    base_de_dic = {e: i for i, e in enumerate(base_directed_edges)}
    ghost_nid = N

    rows, cols, src_ids, dst_ids, tgt_ids = [], [], [], [], []

    for i, j in base_directed_edges:
        row = base_de_dic[(i, j)]
        i_nid, j_nid = node_to_idx[i], node_to_idx[j]
        # base -> base: (i->j) -> (j->k)
        for k in G.neighbors(j):
            if k != i:
                rows.append(row)
                cols.append(base_de_dic[(j, k)])
                src_ids.append(i_nid)
                dst_ids.append(j_nid)
                tgt_ids.append(node_to_idx[k])
        # base -> ghost: (i->j) -> (j->GHOST)
        rows.append(row)
        cols.append(n_base + 2 * j_nid + 1)
        src_ids.append(i_nid)
        dst_ids.append(j_nid)
        tgt_ids.append(ghost_nid)
        # ghost -> base: (GHOST->i) -> (i->j)
        rows.append(n_base + 2 * i_nid)
        cols.append(row)
        src_ids.append(ghost_nid)
        dst_ids.append(i_nid)
        tgt_ids.append(j_nid)

    # ghost -> ghost: (m->GHOST) -> (GHOST->k), m != k
    nids = [node_to_idx[n] for n in G.nodes()]
    for m_nid in nids:
        for k_nid in nids:
            if m_nid != k_nid:
                rows.append(n_base + 2 * m_nid + 1)
                cols.append(n_base + 2 * k_nid)
                src_ids.append(m_nid)
                dst_ids.append(ghost_nid)
                tgt_ids.append(k_nid)

    # Undirected base edges as (M, 2) integer node-index array; the first M
    # directed edges follow the same order, so the first half of a per-step
    # directed-edge mask selects the active base edges.
    base_pairs = np.array([(node_to_idx[u], node_to_idx[v]) for u, v in G.edges()], dtype=np.int32).reshape(-1, 2)

    return _FreshTriples(
        np.array(rows, dtype=np.int32),
        np.array(cols, dtype=np.int32),
        np.array(src_ids, dtype=np.int32),
        np.array(dst_ids, dtype=np.int32),
        np.array(tgt_ids, dtype=np.int32),
        node_to_idx,
        n_base,
        N,
        base_pairs,
    )


def _step_layout(pre, active_de_mask, gidx):
    """Lay out the current ghost-edge subgraph assembled from precomputed edge arrays.

    The ghost-edge graph is NOT rebuilt by looping over ``G.edges()``: the
    active base edges are selected by masking ``pre.base_pairs`` (integer node
    indices, stable order) with the first half of ``active_de_mask``, and ghost
    edges attach GHOST (index N) to the per-step ghost nodes ``gidx``. Layout
    keys are the integer node ids, so positions map directly into the stable
    index space.

    Args:
        pre: ``_FreshTriples`` precomputed at sampler init.
        active_de_mask: Bool array over base directed edges; True = both endpoints active.
        gidx: Node indices of the ghost-connected nodes at this step.

    Returns:
        pos_step: (N+1, 2) positions in the stable index space (row N = GHOST),
        or None if the ghost-edge graph has no edges at all.
    """
    n_base = pre.n_base_de
    edge_sel = pre.base_pairs[active_de_mask[: n_base // 2]]
    if edge_sel.shape[0] == 0 and len(gidx) == 0:
        return None

    Gg = nx.Graph()
    Gg.add_edges_from(edge_sel.tolist())
    Gg.add_edges_from(zip(gidx.tolist(), itertools.repeat(pre.N)))
    layout = nx.planar_layout(Gg)

    # Inactive nodes keep placeholder positions that are never read (all their
    # directed edges are masked out downstream).
    pos_step = np.zeros((pre.N + 1, 2), dtype=np.float64)
    lay_idx = np.fromiter(layout.keys(), dtype=np.intp, count=len(layout))
    pos_step[lay_idx] = np.array(list(layout.values()), dtype=np.float64)
    return pos_step


def _compute_log_ratio_fresh(pre, active_de_mask, base_tanh, ghost_info):
    """Compute log(Z_plus / Z_minus) by building a fresh B matrix for the ghost-edge graph.

    Unlike the incremental approach (``BMatrixBuilder.build_B_from_mask``) used by
    ``LatticeIsing``, the turning angles are recomputed at every sampling step from a
    fresh ``planar_layout`` of the actual ghost-edge subgraph. This ensures the Kac-Ward
    turning angles are consistent with a valid planar embedding. The per-step cost is
    kept low without looping over ``G.edges()``: the ghost-edge subgraph is assembled
    from precomputed edge arrays selected by boolean masks (see ``_step_layout``), and
    the triple structure is static — it comes from index arrays precomputed once by
    ``_precompute_fresh_triples`` (``pre``), with the active triples selected by
    vectorized boolean masking instead of a per-step Python triple loop.

    **Why a fresh embedding is needed for general planar graphs:**
    During autoregressive sampling, nodes are removed one-by-one from the graph.
    For grid graphs, the remaining subgraph is always a sub-grid, so a ghost node
    placed outside the bounding box remains in the outer face. For arbitrary planar
    graphs, removing a node can change which face is the outer face, so the ghost
    node must be re-placed via a new planar embedding at each step.

    Args:
        pre: ``_FreshTriples`` precomputed at sampler init.
        active_de_mask: Bool array over base directed edges; True = both endpoints active.
        base_tanh: tanh(beta*J) per base directed edge (from the sampling loop).
        ghost_info: Dict mapping boundary node m -> (w_plus, J_vm).

    Returns:
        log_ratio: float, the log ratio log(Z_plus / Z_minus).
    """
    node_to_idx = pre.node_to_idx
    N, n_base = pre.N, pre.n_base_de
    ghost_nodes = sorted(ghost_info.keys())
    gidx = np.fromiter((node_to_idx[m] for m in ghost_nodes), dtype=np.intp, count=len(ghost_nodes))

    pos_step = _step_layout(pre, active_de_mask, gidx)
    if pos_step is None:  # ghost-edge graph has no edges -> ghost_info is empty
        return 0.0

    # Active directed edges over the full stable index space (base + ghost slots)
    edge_active = np.zeros(n_base + 2 * N, dtype=bool)
    edge_active[:n_base] = active_de_mask
    if len(gidx):
        edge_active[n_base + 2 * gidx] = True
        edge_active[n_base + 2 * gidx + 1] = True
    n_total = int(edge_active.sum())

    # Select active triples and compress to contiguous directed-edge indices
    triple_mask = edge_active[pre.rows] & edge_active[pre.cols]
    sel = np.nonzero(triple_mask)[0]
    if sel.size == 0:
        return sum(logcosh(ghost_info[m][0]) - logcosh(ghost_info[m][0] - 2 * ghost_info[m][1]) for m in ghost_nodes)

    remap = np.cumsum(edge_active, dtype=np.int32) - 1
    rows = remap[pre.rows[sel]]
    cols = remap[pre.cols[sel]]

    # Vectorized turning angles from the fresh positions
    k2j = pos_step[pre.dst_ids[sel]] - pos_step[pre.tgt_ids[sel]]
    j2i = pos_step[pre.src_ids[sel]] - pos_step[pre.dst_ids[sel]]
    angles = (np.arctan2(k2j[:, 1], k2j[:, 0]) - np.arctan2(j2i[:, 1], j2i[:, 0]) + np.pi) % (2 * np.pi) - np.pi
    data = np.exp(0.5j * angles)

    B = scipy.sparse.coo_matrix((data, (rows, cols)), shape=(n_total, n_total), dtype=np.complex128)

    # D arrays for both configurations (plus and minus) over the stable index space
    Dp_full = np.zeros(n_base + 2 * N, dtype=np.complex128)
    Dm_full = np.zeros(n_base + 2 * N, dtype=np.complex128)
    Dp_full[:n_base] = base_tanh
    Dm_full[:n_base] = base_tanh
    logcosh_term = 0.0
    if ghost_nodes:
        wp = np.array([ghost_info[m][0] for m in ghost_nodes])
        jv = np.array([ghost_info[m][1] for m in ghost_nodes])
        Dp_full[n_base + 2 * gidx] = Dp_full[n_base + 2 * gidx + 1] = np.tanh(wp)
        Dm_full[n_base + 2 * gidx] = Dm_full[n_base + 2 * gidx + 1] = np.tanh(wp - 2 * jv)
        logcosh_term = float(np.sum(logcosh(wp) - logcosh(wp - 2 * jv)))
    Dp_data = Dp_full[edge_active]
    Dm_data = Dm_full[edge_active]

    # A = I - B @ diag(Dm_data) via column-scaling
    B_coo = B.tocoo()
    scaled = -B_coo.data * Dm_data[B_coo.col]
    diag_idx = np.arange(n_total)
    A = scipy.sparse.coo_matrix(
        (
            np.concatenate([scaled, np.ones(n_total, dtype=np.complex128)]),
            (np.concatenate([B_coo.row, diag_idx]), np.concatenate([B_coo.col, diag_idx])),
        ),
        shape=(n_total, n_total),
        dtype=np.complex128,
    ).tocsc()

    # Matrix determinant lemma: det(I-BDp)/det(I-BDm) = det(I + V^T A^{-1} U)
    U, V = factorize_UV(B.tocsc(), Dm_data, Dp_data)
    VtAinvU = compute_VtAinvU(A, U, V)
    I_plus = VtAinvU + np.eye(VtAinvU.shape[0], dtype=np.complex128)
    sign, logabsdet = np.linalg.slogdet(I_plus)
    logdet = logabsdet + (np.log(sign) if np.iscomplexobj(sign) else np.log(np.abs(sign)))
    logdet = np.real(logdet)

    return float(logcosh_term + 0.5 * logdet)
