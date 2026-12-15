"""Batched sampling path: one shared factorization per step, vectorized over samples.

Additive to the loop path (``_core.py`` / ``_bmatrix.py`` / ``sampler.py``), which stays
the default; nothing here mutates loop-path state (``sampler._worker_state`` is never
touched from this side).

The autoregressive trajectory of a lattice model is a function of the raster order
alone: the per-step active mask and ghost (``process_nodes``) set are identical across
samples, and the per-sample dependence enters only through the ghost-field *values*.
:func:`_step_plans` walks the order once and records that structure, and
:func:`_step_precompute` turns it into the per-step shared factors (one ``B_t``, one
``A_0`` LU, the ghost solve ``Wg``) that all samples of a step reuse.

The loop path drops boundary nodes whose frozen-neighbour field cancels
(``h_m == 0``), which would make the ghost set sample-dependent. The step plans keep
every ``process_nodes`` entry as a ghost instead — a zero-field ghost slot is inert
(its tanh entries vanish on both sides of the flip, so it contributes nothing to the
determinant or the ratio).

:func:`_ghost_fields` then evaluates every sample-dependent scalar of a step —
``h_m``, ``w±``, the flattened ghost tanh values and the ``logcosh`` term — for a
whole ``(S, N)`` batch at once, and :func:`_batched_log_ratio` turns those into the
per-sample log-ratios with stacked ``slogdet`` calls, chunked over samples to a fixed
memory budget. The ratio is evaluated directly as a ratio of two determinants
(see :func:`_batched_log_ratio` for why that matters numerically).

:func:`batched_sample` is the driver: one Python loop over the steps, everything
sample-dependent vectorized over the batch, returning the same
``(n_samples, Lx, Ly)`` configs and ``(n_samples,)`` log_probs as
:func:`~pykacward.sample_batch`.

Passing ``device=`` runs the per-step algebra of every step on a torch device
instead (batched complex128 linear algebra, fp64 accumulation of the logits and
``log_probs``, the per-step factorization staying on the CPU), leaving the numpy
path untouched.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from pykacward._bmatrix import BMatrixBuilder
from pykacward._core import LatticeIsing
from pykacward._math import logcosh, logsigmoid, sigmoid


class _StepPlan:
    """Config-independent structure of one autoregressive sampling step.

    Attributes:
        node: Node processed at this step (raster order).
        is_last: True for the final step: no B matrix is built and the local field
            xi runs over all neighbours (every other node is frozen by then).
        active_mask: ``(n_de_base,)`` bool array, own copy — the base directed-edge
            activity mask after removing ``node``, i.e. exactly the array the loop
            path passes to ``build_B_from_mask`` at this step.
        ghost_nodes: The FULL ``process_nodes`` as a sorted list of node labels (the
            order ``build_B_from_mask`` expects); zero-field ghosts are kept, see the
            module docstring.
        j_vm: ``(G,)`` float array, ``beta * J[v, m]`` per ghost, 0.0 when ``m`` is
            not adjacent to ``v``.
        h_ptr, h_idx, h_w: CSR-style gathers of the frozen-neighbour field: segment
            ``i`` (``h_ptr[i]:h_ptr[i+1]``) holds one ``(flat index, beta * J)`` pair
            per frozen neighbour of ghost ``i``, so
            ``h_m = sum(h_w[seg] * config_flat[h_idx[seg]])``.
        xi_idx, xi_w: Frozen-neighbour gather for the local field at ``node``:
            ``xi = sum(xi_w * config_flat[xi_idx])``.
    """

    __slots__ = (
        "node",
        "is_last",
        "active_mask",
        "ghost_nodes",
        "j_vm",
        "h_ptr",
        "h_idx",
        "h_w",
        "xi_idx",
        "xi_w",
    )

    def __init__(self, node, is_last, active_mask, ghost_nodes, j_vm, h_ptr, h_idx, h_w, xi_idx, xi_w):
        self.node = node
        self.is_last = is_last
        self.active_mask = active_mask
        self.ghost_nodes = ghost_nodes
        self.j_vm = j_vm
        self.h_ptr = h_ptr
        self.h_idx = h_idx
        self.h_w = h_w
        self.xi_idx = xi_idx
        self.xi_w = xi_w

    @property
    def n_ghost(self):
        """Number of ghost slots at this step (full ``process_nodes``)."""
        return len(self.ghost_nodes)


def _step_plans(model, beta):
    """Walk the sampling order once and record the per-step structure.

    Dry run of the ``LatticeIsing`` raster trajectory with no spin values: every
    quantity recorded here is a function of the order alone, so it is shared by all
    samples. Only the *values* the gathers select (``h_m``, ``xi``, the ghost tanh
    entries) remain sample-dependent and are computed per batch by
    :func:`_ghost_fields`.

    Args:
        model: A :class:`~pykacward._core.LatticeIsing` instance. Its lazy sampler
            init (``_init_sampler``) is triggered if it has not run yet, exactly as
            ``sample`` would; nothing else on the model is mutated.
        beta: Inverse temperature (bakes ``beta * J`` into the stored weights).

    Returns:
        List of :class:`_StepPlan`, one per sampling step (``len == num_nodes``).
        Ghost slot ``i`` of a plan corresponds to ghost column block ``i`` of the
        ``B_t`` that ``build_B_from_mask(plan.active_mask, plan.ghost_nodes)`` builds
        (``(GHOST, m) -> n_active + 2*i``, ``(m, GHOST) -> n_active + 2*i + 1``).
    """
    if not isinstance(model, LatticeIsing):
        raise ValueError(
            "batched_sample supports LatticeIsing (grid) models only: the batched path relies "
            "on the fixed ghost position and the precomputed B structure of the incremental "
            f"builder. Got {type(model).__name__}."
        )

    G = model.G
    if model._b_builder is None:
        model._init_sampler()
    builder = model._b_builder
    order = model._order
    n_steps = len(order)
    ly = model._Ly  # flat config index of (i, j) is i * Ly + j, matching _format_output

    frozen = set()
    active_nodes = set(G.nodes())
    boundary = set()
    active_mask = np.ones(builder.n_de_base, dtype=bool)

    plans = []
    for idx, v in enumerate(order):
        is_last = idx == n_steps - 1
        if is_last:
            # No B matrix is built at the last step and every neighbour is frozen. The
            # mask is copied anyway so every plan owns its array (no aliasing with the
            # previous step's plan).
            ghost_nodes = []
            active_mask = active_mask.copy()
        else:
            # Mirror `_core.py:sample` step for step: node removal, then process_nodes.
            active_mask = active_mask.copy()
            active_mask[builder.get_node_de_indices(v)] = False
            active_nodes.discard(v)
            boundary.discard(v)

            process_nodes = set(boundary)
            for nbr in G.neighbors(v):
                if nbr not in frozen and nbr in active_nodes:
                    process_nodes.add(nbr)
            # Keep every process node as a ghost — no h_m == 0 drop (see module docstring).
            ghost_nodes = sorted(process_nodes)

        n_ghost = len(ghost_nodes)
        j_vm = np.zeros(n_ghost, dtype=np.float64)
        h_idx, h_w, h_ptr = [], [], np.empty(n_ghost + 1, dtype=np.int32)
        h_ptr[0] = 0
        for i, m in enumerate(ghost_nodes):
            if G.has_edge(v, m):
                j_vm[i] = beta * G[v][m]["weight"]
            for nbr in G.neighbors(m):
                if nbr in frozen:
                    h_idx.append(nbr[0] * ly + nbr[1])
                    h_w.append(beta * G[nbr][m]["weight"])
            h_ptr[i + 1] = len(h_idx)

        xi_idx, xi_w = [], []
        for nbr in G.neighbors(v):
            if nbr in frozen:  # at the last step this selects every neighbour
                xi_idx.append(nbr[0] * ly + nbr[1])
                xi_w.append(beta * G[v][nbr]["weight"])

        plans.append(
            _StepPlan(
                node=v,
                is_last=is_last,
                active_mask=active_mask,
                ghost_nodes=ghost_nodes,
                j_vm=j_vm,
                h_ptr=h_ptr,
                h_idx=np.array(h_idx, dtype=np.int32),
                h_w=np.array(h_w, dtype=np.float64),
                xi_idx=np.array(xi_idx, dtype=np.int32),
                xi_w=np.array(xi_w, dtype=np.float64),
            )
        )

        frozen.add(v)
        for nbr in G.neighbors(v):
            if nbr not in frozen and nbr in active_nodes:
                boundary.add(nbr)

    return plans


class _StepCache:
    """Per-step factors shared by every sample crossing the step.

    Attributes:
        plan: The :class:`_StepPlan` of this step.
        wg: ``(2 * G, 2 * G)`` complex ghost-row block ``W[ghost_cols, :]`` of the
            solve ``W = A_0^{-1}(-B_t[:, ghost_cols])`` against the shared LU, where
            ``A_0 = I - B_t @ diag(Dp_base, 0_ghosts)`` is the Kac-Ward matrix of the
            active subgraph with every ghost field zeroed. It carries the whole
            per-sample ghost update: ``A_0 + W diag(c) Sel^T`` has determinant
            ``det(A_0) * det(I + Wg diag(c))`` (matrix determinant lemma), with ``c``
            the sample's ghost tanh values flattened like ``ghost_cols`` — one
            directed-edge column ``(2i, 2i + 1)`` per ghost slot ``i``. ``None``
            only at the last step — which is also the only ghost-free step, no B
            being built there — where the log-ratio is exactly 0. Step 0 is *not*
            ghost-free: its ghosts are ``node``'s neighbours, held at fields
            ``w± = ±J_vm`` (nothing is frozen yet); the model's global spin-flip
            symmetry still drives that step's ratio to ~0, through the
            determinants rather than the ``None`` short-circuit.
    """

    __slots__ = ("plan", "wg")

    def __init__(self, plan, wg):
        self.plan = plan
        self.wg = wg


def _build_A0(B, Dp_base):
    """Assemble ``A_0 = I - B @ diag(Dp_base, 0_ghosts)`` by column scaling.

    The ``A = I - B @ Dm`` assembly pattern of ``_bmatrix.py`` with the ghost diagonal
    entries zeroed: ghost columns of ``A_0`` reduce to unit vectors and the base block
    is the Kac-Ward matrix of the active subgraph (positive determinant), so ``A_0``
    is nonsingular. ``B`` has no diagonal entries (non-backtracking transitions only),
    so the appended diagonal ones never collide with a scaled entry.

    Args:
        B: Sparse CSC ``B_t`` with ``n_active`` base columns followed by ``2 * G``
            ghost columns.
        Dp_base: ``(n_active,)`` complex ``tanh(beta * J)`` per active base directed edge.

    Returns:
        Sparse CSC ``A_0`` of shape ``(n_active + 2 * G, n_active + 2 * G)``.
    """
    n = B.shape[0]
    B_coo = B.tocoo()
    Dm_data = np.concatenate([Dp_base, np.zeros(n - len(Dp_base), dtype=np.complex128)])
    scaled = -B_coo.data * Dm_data[B_coo.col]
    diag = np.arange(n)
    return sp.coo_matrix(
        (
            np.concatenate([scaled, np.ones(n, dtype=np.complex128)]),
            (np.concatenate([B_coo.row, diag]), np.concatenate([B_coo.col, diag])),
        ),
        shape=(n, n),
        dtype=np.complex128,
    ).tocsc()


def _step_precompute(model, beta):
    """Build the per-step shared ``B_t``, ``A_0`` LU and ghost solve.

    One ``build_B_from_mask`` call, one sparse LU and one operand solve per step,
    shared by all samples crossing that step — quantities the loop path rebuilds per
    *sample*. ``A_0`` zeroes every ghost field, so the per-sample dependence enters
    downstream as a rank-G determinant update (see :class:`_StepCache`) instead of a
    fresh factorization per sample. The LU itself is discarded once ``wg`` is solved:
    nothing downstream needs it, and the factors are the largest object per step.

    Args:
        model: A :class:`~pykacward._core.LatticeIsing` instance (its lazy sampler init
            is triggered by :func:`_step_plans`).
        beta: Inverse temperature.

    Returns:
        List of :class:`_StepCache`, one per sampling step (``len == num_nodes``).
    """
    plans = _step_plans(model, beta)
    builder = model._b_builder
    G = model.G
    base_weights = np.array([G[u][v]["weight"] for (u, v) in builder.base_directed_edges])
    base_tanh = np.tanh(base_weights * beta).astype(np.complex128)

    caches = []
    for plan in plans:
        wg = None
        if not plan.is_last:
            B, n_active, _ = builder.build_B_from_mask(plan.active_mask, plan.ghost_nodes)
            lu0 = spla.splu(_build_A0(B, base_tanh[plan.active_mask]))
            n_g = 2 * plan.n_ghost
            if n_g:
                ghost_cols = np.empty(n_g, dtype=np.int32)
                ghost_cols[0::2] = np.arange(n_active, n_active + n_g, 2)
                ghost_cols[1::2] = ghost_cols[0::2] + 1
                W = np.asarray(lu0.solve(np.asfortranarray(-B[:, ghost_cols].toarray())))
                wg = np.ascontiguousarray(W[ghost_cols, :])
        caches.append(_StepCache(plan, wg))
    return caches


# Chunk memory budget of the batched ratio algebra: the stacked per-sample determinant
# buffers of one chunk are cut so that S_chunk * n_g^2 * 16 B stays under ~100 MB, with
# n_g = 2 * |boundary| the directed-edge ghost width.
_CHUNK_BUDGET_BYTES = 100 << 20


def _segment_reduce(values, ptr, n_seg):
    """Sum ``values`` over the CSR-style segments ``ptr[i]:ptr[i+1]`` along the last axis.

    Raw ``np.add.reduceat`` misreports empty segments (it returns the element at the
    segment start instead of 0) and rejects a segment start at ``len(values)``; both are
    fixed here, so a ghost slot with no frozen neighbour yields ``h_m = 0``.

    Args:
        values: ``(..., nnz)`` array; the last axis is the concatenated segments.
        ptr: ``(n_seg + 1,)`` int array of segment boundaries into the last axis.
        n_seg: Number of segments (``len(ptr) - 1``; may be 0).

    Returns:
        ``(..., n_seg)`` array of per-segment sums.
    """
    if values.shape[-1] == 0:
        return np.zeros(values.shape[:-1] + (n_seg,), dtype=values.dtype)
    starts = ptr[:-1]
    # One zero sentinel keeps every segment end in bounds when the trailing segments are
    # empty (reduceat rejects a start index == len(values), and clamping it would also
    # truncate the *preceding* segment, whose end is that same index). An interior empty
    # segment still returns values[start] instead of 0, so empty slots are masked below.
    padded = np.concatenate([values, np.zeros(values.shape[:-1] + (1,), dtype=values.dtype)], axis=-1)
    out = np.add.reduceat(padded, starts, axis=-1)
    out[..., starts == ptr[1:]] = 0.0
    return out


def _flatten_slots(values):
    """Duplicate per-slot values onto their even/odd directed edges: ``(S, G) -> (S, 2G)``.

    Ghost slot ``i`` owns directed-edge columns ``2*i`` and ``2*i + 1`` of ``wg``
    (see :class:`_StepCache`), so every per-slot quantity enters the determinant
    through this layout.

    Args:
        values: ``(S, G)`` array.

    Returns:
        ``(S, 2G)`` array with ``out[:, 2*i] == out[:, 2*i + 1] == values[:, i]``.
    """
    out = np.empty((values.shape[0], 2 * values.shape[1]), dtype=values.dtype)
    out[:, 0::2] = out[:, 1::2] = values
    return out


class _GhostFields:
    """Per-sample ghost-field values at one step, batched over samples.

    All sample-dependent scalars of a step that :func:`_step_plans`' gathers select,
    computed once per step for a whole ``(S, N)`` batch. Slot axis ``G`` is
    ``plan.n_ghost``; the directed-edge axis is the ``2G`` column layout of
    :class:`_StepCache`.

    Attributes:
        c_plus, c_minus: ``(S, 2G)`` float, ``tanh(w_plus)``, ``tanh(w_minus)``
            flattened to directed edges — the ghost diagonals of the plus and minus
            configuration at ``plan.node``.
        logcosh_term: ``(S,)`` float, ``sum(logcosh(w_plus) - logcosh(w_minus))``.
    """

    __slots__ = ("c_plus", "c_minus", "logcosh_term")

    def __init__(self, c_plus, c_minus, logcosh_term):
        self.c_plus = c_plus
        self.c_minus = c_minus
        self.logcosh_term = logcosh_term


def _ghost_fields(plan, configs_flat):
    """Compute the per-sample ghost fields of one step for a whole batch.

    From a batch of flat spin configurations and the step's gathers
    (``h_ptr``/``h_idx``/``h_w``, ``j_vm``), vectorized over samples — the per-sample
    fields the loop path recomputes with Python loops per sample.

    Args:
        plan: The step's :class:`_StepPlan`.
        configs_flat: ``(S, N)`` array of spin values (±1); column ``f`` is flat config
            index ``f = i * Ly + j`` (the ``_format_output`` raster layout).

    Returns:
        A :class:`_GhostFields` instance; empty arrays and a zero ``logcosh_term`` at
        ghost-free steps (the last step only).
    """
    s = configs_flat.shape[0]
    if plan.n_ghost == 0:
        empty = np.zeros((s, 0), dtype=np.float64)
        return _GhostFields(c_plus=empty, c_minus=empty.copy(), logcosh_term=np.zeros(s, dtype=np.float64))

    h_m = _segment_reduce(configs_flat[:, plan.h_idx] * plan.h_w[None, :], plan.h_ptr, plan.n_ghost)
    w_plus = h_m + plan.j_vm[None, :]
    w_minus = h_m - plan.j_vm[None, :]
    return _GhostFields(
        c_plus=_flatten_slots(np.tanh(w_plus)),
        c_minus=_flatten_slots(np.tanh(w_minus)),
        logcosh_term=np.sum(logcosh(w_plus) - logcosh(w_minus), axis=1),
    )


def _batched_log_ratio(cache, fields, budget_bytes=_CHUNK_BUDGET_BYTES):
    """Batched per-sample log-ratio at one step.

    With ``A(d) = I - B_t @ diag(Dp_base, d)`` the Kac-Ward matrices of the step's two
    spin configurations (``node`` up / down), the matrix determinant lemma gives, for
    either ghost diagonal ``d`` flattened to directed edges as ``c``:

        det(A(d)) = det(A_0) * det(I + wg diag(c))

    so the common ``det(A_0)`` cancels from the plus/minus ratio and

        log_ratio = 0.5 * (log|det(I + wg diag(c+))| - log|det(I + wg diag(c-))|)
                    + logcosh_term

    — plus and minus stacked into one ``slogdet`` call over ``(2 * S_chunk, n_g, n_g)``,
    with no per-sample solve. The direct evaluation matters numerically: near the
    low-temperature near-singularities of the Kac-Ward determinant, reducing the same
    ratio through the shared ``A_0`` (a rank-k update chain) loses up to ~1e-4 per step
    to cancellation between its two O(1) terms, while this form stays at ~1e-11.

    Args:
        cache: The step's :class:`_StepCache` (``wg is None`` only at the last step —
            also the only ghost-free step — where the ratio is exactly 0. Step 0 is
            not ghost-free and runs the determinants, but nothing is frozen there,
            so the model's global spin-flip symmetry makes its ratio come out ~0).
        fields: The step's :class:`_GhostFields` for the same batch.
        budget_bytes: Chunk memory budget — samples are processed in chunks of
            ``budget_bytes // (2 * n_g^2 * 16)`` so the stacked ``(2 * S_chunk, n_g,
            n_g)`` complex128 determinant buffer stays bounded.

    Returns:
        ``(S,)`` float array of per-sample log-ratios.
    """
    s = fields.logcosh_term.shape[0]
    if cache.wg is None:
        return np.zeros(s, dtype=np.float64)

    n_g = cache.wg.shape[0]
    chunk = int(max(1, min(s, budget_bytes // (2 * n_g * n_g * 16))))
    eye = np.eye(n_g, dtype=np.complex128)
    out = np.empty(s, dtype=np.float64)
    for lo in range(0, s, chunk):
        hi = min(lo + chunk, s)
        stacked = np.concatenate([fields.c_plus[lo:hi], fields.c_minus[lo:hi]], axis=0)
        H = eye[None, :, :] + cache.wg[None, :, :] * stacked[:, None, :]
        logabsdet = np.linalg.slogdet(H)[1]
        half = hi - lo
        out[lo:hi] = 0.5 * (logabsdet[:half] - logabsdet[half:]) + fields.logcosh_term[lo:hi]
    return out


def _uniform_stream(n_samples, n_steps, seed):
    """Uniform draws for the flip decisions, one per sample and per step.

    Row ``i`` holds the ``n_steps`` uniforms sample ``i`` consumes in step order,
    so the driver only ever indexes ``uniforms[:, idx]`` and stays agnostic to how
    the rows are derived.

    The rows replicate the loop path's stream exactly: ``sampler._seed_sample_rng``
    seeds the global legacy RNG with ``SeedSequence([seed, i])`` and
    :meth:`~pykacward._core.LatticeIsing.sample` then draws one scalar
    ``np.random.rand()`` per step, so row ``i`` is one vectorized
    ``random_sample(n_steps)`` on a ``RandomState`` seeded the same way — the
    legacy stream to ``n_steps`` single draws. Deriving each row here from its own
    ``RandomState`` (instead of driving the global one) leaves
    ``sampler._worker_state`` and the global RNG untouched.

    Args:
        n_samples: Number of samples (rows).
        n_steps: Number of per-sample uniform draws (columns).
        seed: Seed for the sampling RNG (``None`` = entropy, not reproducible).

    Returns:
        ``(n_samples, n_steps)`` float64 array of uniforms in ``[0, 1)``.
    """
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1, dtype=np.uint32)[0])
    rows = np.empty((n_samples, n_steps), dtype=np.float64)
    for i in range(n_samples):
        state = np.random.SeedSequence([seed, i]).generate_state(1, dtype=np.uint32)
        rows[i] = np.random.RandomState(int(state[0])).random_sample(n_steps)
    return rows


def batched_sample(model, beta, n_samples, seed=None, chunk_size=None, device=None):
    """Draw ``n_samples`` iid samples from ``model`` at ``beta`` with the batched path.

    An O(steps) Python loop over the step plans: every sample-dependent quantity of
    a step — the ghost fields, the determinant log-ratios, the local field ``xi``
    and the flip decision — is evaluated for a chunk of samples at once, so the
    per-sample Python overhead of the loop path
    (:meth:`~pykacward._core.LatticeIsing.sample`) collapses to one vectorized pass
    per step. The per-step structure (``B_t``, ``A_0`` LU, ghost solve) is factored
    once by :func:`_step_precompute` and shared by all samples.

    The step itself is the loop path's exact rule, vectorized over the chunk:

        logit = 2 * xi + log_ratio ,  s_v = +1 if u < sigmoid(logit) else -1
        log_probs += logsigmoid(logit) if s_v == 1 else logsigmoid(-logit)

    Spins are frozen in raster order exactly as on the loop path, so the draws are
    the same autoregressive-chain samples; only the evaluation is batched.

    Args:
        model: A :class:`~pykacward._core.LatticeIsing` instance (other model types
            raise ``ValueError`` through :func:`_step_plans`).
        beta: Inverse temperature.
        n_samples: Number of iid samples (must be positive).
        seed: Seed for the sampling RNG (non-negative int, or ``None``).
        chunk_size: Samples processed per vectorized pass within a step
            (default: the whole batch; ``_batched_log_ratio``'s memory budget
            still bounds the per-step ``(..., n_g, n_g)`` stacks regardless).
        device: ``None`` (default) keeps the numpy path; any torch device
            (``"cuda"``, ``"cuda:0"``, ...) runs the per-step algebra of every
            step on it instead (:func:`_batched_sample_torch`) — batched
            complex128 linear algebra with fp64 accumulation of the logits and
            ``log_probs``, the per-step factorization staying on the CPU. Needs
            the optional torch dependency.

    Returns:
        ``(configs, log_probs)`` with the :func:`~pykacward.sample_batch` layout:
        ``configs`` int array of shape ``(n_samples, Lx, Ly)`` and ``log_probs``
        float array of shape ``(n_samples,)``.
    """
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    if seed is not None and int(seed) < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    if device is not None:
        return _batched_sample_torch(model, beta, n_samples, seed, chunk_size, device)

    caches = _step_precompute(model, beta)
    ly, n_steps = model._Ly, len(caches)
    chunk = n_samples if chunk_size is None else min(max(1, int(chunk_size)), n_samples)

    # Flat configs (raster layout, flat index = i * Ly + j): a sample's spins are
    # written once, when its node is processed, and read at later steps — so a chunk
    # slice is a live view into the whole batch and the per-step gathers see exactly
    # the frozen prefix (0 elsewhere) the loop path would.
    configs = np.zeros((n_samples, model.num_nodes), dtype=np.int8)
    log_probs = np.zeros(n_samples, dtype=np.float64)
    uniforms = _uniform_stream(n_samples, n_steps, seed)

    for idx, cache in enumerate(caches):
        plan = cache.plan
        u = uniforms[:, idx]
        for lo in range(0, n_samples, chunk):
            hi = min(lo + chunk, n_samples)
            part = configs[lo:hi]  # view: the spin write below freezes the samples
            fields = _ghost_fields(plan, part)
            logit = 2.0 * np.sum(plan.xi_w[None, :] * part[:, plan.xi_idx], axis=1) + _batched_log_ratio(cache, fields)
            pp = sigmoid(logit)
            flip = u[lo:hi] < pp
            log_probs[lo:hi] += np.where(flip, logsigmoid(logit), logsigmoid(-logit))
            part[:, plan.node[0] * ly + plan.node[1]] = np.where(flip, 1, -1)

    return configs.reshape(n_samples, model._Lx, ly).astype(int), log_probs


# ---------------------------------------------------------------------------
# Torch GPU backend
# ---------------------------------------------------------------------------


def _torch_module():
    """Import torch lazily: only the ``device=...`` path pays for the import.

    Raises:
        ValueError: If torch is not installed (it is an optional dependency —
            the CPU install stays torch-free).
    """
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - only without the gpu extra
        raise ValueError(
            "batched_sample(device=...) needs the optional torch dependency — "
            "install it (pyproject's gpu extra) to use the GPU backend"
        ) from exc
    return torch


def _torch_logcosh(x):
    """Elementwise torch twin of :func:`pykacward._math.logcosh` (same formula)."""
    torch = _torch_module()
    ax = torch.abs(x)
    return ax + torch.log1p(torch.exp(-2.0 * ax)) - float(np.log(2.0))


def _torch_logsigmoid(x):
    """Stable torch twin of :func:`pykacward._math.logsigmoid` (same formula)."""
    torch = _torch_module()
    return torch.where(x >= 0, -torch.log1p(torch.exp(-x)), x - torch.log1p(torch.exp(x)))


class _StepCacheT:
    """One step's sample-reused operands resident on a torch device.

    The per-step factorization stays on the CPU (scipy SuperLU, shared by every
    sample and amortizable per (model, beta)); only the ghost solve ``wg`` is
    uploaded, alongside the scalar gathers the ghost fields and the local field
    need: ``h_idx``/``h_w`` with the ``nnz -> slot`` map ``seg_id`` for
    ``index_add``, ``xi_idx``/``xi_w`` and ``j_vm``. All tensors live on one
    device; the ghost fields, the logits and ``log_probs`` accumulate in float64.

    Attributes:
        n_ghost: Ghost slots at this step (0 only at the last step).
        wg: ``(2G, 2G)`` complex128, the CPU cache's ``wg`` (see
            :class:`_StepCache`); ``None`` at the last step — the only ghost-free
            step — where the log-ratio is exactly 0.
    """

    __slots__ = ("n_ghost", "h_idx", "seg_id", "h_w", "xi_idx", "xi_w", "j_vm", "wg")

    def __init__(self, **fields):
        for name in self.__slots__:
            setattr(self, name, fields[name])


def _step_cache_torch(cache, device):
    """Upload one step's ghost solve and gathers to ``device``.

    Args:
        cache: The step's :class:`_StepCache` (CPU side).
        device: A torch device (the step's tensors are moved there).

    Returns:
        A :class:`_StepCacheT`; ``wg is None`` only at the last step (the only
        ghost-free step), mirroring the numpy path's exact-0.
    """
    torch = _torch_module()
    plan = cache.plan

    def dev(array, dtype):
        return torch.as_tensor(np.ascontiguousarray(array), dtype=dtype, device=device)

    return _StepCacheT(
        n_ghost=plan.n_ghost,
        h_idx=dev(plan.h_idx, torch.int64),
        seg_id=dev(np.repeat(np.arange(plan.n_ghost), np.diff(plan.h_ptr)), torch.int64),
        h_w=dev(plan.h_w, torch.float64),
        xi_idx=dev(plan.xi_idx, torch.int64),
        xi_w=dev(plan.xi_w, torch.float64),
        j_vm=dev(plan.j_vm, torch.float64),
        wg=None if cache.wg is None else dev(cache.wg, torch.complex128),
    )


def _ghost_fields_torch(step_cache, configs_flat):
    """One step's ghost fields for a chunk of flat configs on the device.

    Torch twin of :func:`_ghost_fields`: the frozen-neighbour segments reduce with
    one ``index_add`` (empty segments stay 0 — the ``reduceat`` sentinel problem
    does not arise), ``tanh``/``logcosh`` run in float64, and the per-slot values
    are duplicated onto the even/odd directed edges with ``repeat_interleave``.

    Args:
        step_cache: The step's :class:`_StepCacheT`.
        configs_flat: ``(S, N)`` int8 view of the batch (the frozen prefix only).

    Returns:
        A :class:`_GhostFields` with empty field tensors and a zero ``logcosh_term``
        at ghost-free steps.
    """
    torch = _torch_module()
    s = configs_flat.shape[0]
    if step_cache.n_ghost == 0:
        empty = torch.zeros((s, 0), dtype=torch.float64, device=configs_flat.device)
        return _GhostFields(
            c_plus=empty, c_minus=empty.clone(), logcosh_term=torch.zeros(s, dtype=torch.float64, device=empty.device)
        )

    h_m = torch.zeros((s, step_cache.n_ghost), dtype=torch.float64, device=configs_flat.device)
    if step_cache.h_idx.numel():
        h_m.index_add_(1, step_cache.seg_id, configs_flat[:, step_cache.h_idx].double() * step_cache.h_w[None, :])
    w_plus = h_m + step_cache.j_vm[None, :]
    w_minus = h_m - step_cache.j_vm[None, :]
    return _GhostFields(
        c_plus=torch.repeat_interleave(torch.tanh(w_plus), 2, dim=1),
        c_minus=torch.repeat_interleave(torch.tanh(w_minus), 2, dim=1),
        logcosh_term=(_torch_logcosh(w_plus) - _torch_logcosh(w_minus)).sum(dim=1),
    )


def _batched_log_ratio_torch(step_cache, fields, budget_bytes=_CHUNK_BUDGET_BYTES):
    """Batched per-sample log-ratio on the device (torch twin of
    :func:`_batched_log_ratio`).

    The same determinant identity — plus and minus stacked into one ``slogdet``
    over ``(2 * S_chunk, n_g, n_g)`` complex128 — with float64 per-sample outputs,
    so the logits and ``log_probs`` accumulate in fp64. Chunked over samples with
    the same budget as the numpy path. The phase of the complex determinant is
    dropped, exactly like the loop path's ``np.real``.

    Args:
        step_cache: The step's :class:`_StepCacheT`.
        fields: The step's :class:`_GhostFields` for the same chunk.
        budget_bytes: Chunk memory budget (see :func:`_batched_log_ratio`).

    Returns:
        ``(S,)`` float64 tensor of per-sample log-ratios; exactly 0 at the last
        step (the only ghost-free step), as on the numpy path.
    """
    torch = _torch_module()
    s = fields.logcosh_term.shape[0]
    if step_cache.wg is None:
        return torch.zeros(s, dtype=torch.float64, device=fields.c_plus.device)

    n_g = step_cache.wg.shape[0]
    chunk = int(max(1, min(s, budget_bytes // (2 * n_g * n_g * 16))))
    eye = torch.eye(n_g, dtype=torch.complex128, device=step_cache.wg.device)
    out = torch.empty(s, dtype=torch.float64, device=fields.c_plus.device)
    for lo in range(0, s, chunk):
        hi = min(lo + chunk, s)
        stacked = torch.cat([fields.c_plus[lo:hi], fields.c_minus[lo:hi]], dim=0)
        H = eye[None, :, :] + step_cache.wg[None, :, :] * stacked[:, None, :]
        logabsdet = torch.linalg.slogdet(H).logabsdet.real
        half = hi - lo
        out[lo:hi] = 0.5 * (logabsdet[:half] - logabsdet[half:]) + fields.logcosh_term[lo:hi]
    return out


def _batched_sample_torch(model, beta, n_samples, seed, chunk_size, device):
    """``batched_sample`` with the per-step algebra on a torch device.

    Same driver rule and layout as the numpy path: the per-step factorization
    stays on the CPU (one sparse LU per step, shared by all samples), the ghost
    solve is uploaded once per step, and everything sample-dependent — ghost
    fields, determinant log-ratios, ``xi``, the flip rule — runs batched on
    ``device``, with the logits and ``log_probs`` accumulated in float64. The
    uniforms come from the same :func:`_uniform_stream`, so a seed drives the
    same decisions the numpy path takes wherever the two paths' log-ratios agree
    to better than the gap between the uniform and the flip threshold.
    """
    torch = _torch_module()
    device = torch.device(device)
    caches = _step_precompute(model, beta)
    ly, n_steps = model._Ly, len(caches)
    chunk = n_samples if chunk_size is None else min(max(1, int(chunk_size)), n_samples)
    step_caches = [_step_cache_torch(cache, device) for cache in caches]

    configs = torch.zeros((n_samples, model.num_nodes), dtype=torch.int8, device=device)
    log_probs = torch.zeros(n_samples, dtype=torch.float64, device=device)
    uniforms = torch.as_tensor(_uniform_stream(n_samples, n_steps, seed), dtype=torch.float64, device=device)

    for idx, (cache, step_cache) in enumerate(zip(caches, step_caches)):
        plan = cache.plan
        u = uniforms[:, idx]
        node_idx = plan.node[0] * ly + plan.node[1]
        for lo in range(0, n_samples, chunk):
            hi = min(lo + chunk, n_samples)
            part = configs[lo:hi]  # view: the spin write below freezes the samples
            fields = _ghost_fields_torch(step_cache, part)
            xi = 2.0 * (part[:, step_cache.xi_idx].double() * step_cache.xi_w[None, :]).sum(dim=1)
            logit = xi + _batched_log_ratio_torch(step_cache, fields)
            pp = torch.sigmoid(logit)
            flip = u[lo:hi] < pp
            log_probs[lo:hi] += torch.where(flip, _torch_logsigmoid(logit), _torch_logsigmoid(-logit))
            part[:, node_idx] = 2 * flip.to(torch.int8) - 1

    return configs.reshape(n_samples, model._Lx, ly).cpu().numpy().astype(int), log_probs.cpu().numpy()
