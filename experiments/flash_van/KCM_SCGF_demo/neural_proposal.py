"""
Neural anchor proposals for the KCM SCGF demo.
==============================================

Motivation
----------
The tractable demo builds each anchor proposal from the exact backward vector
h(x) = [exp(t W_s^T) 1](x).  A reviewer can fairly ask whether we are then
demonstrating *our method* or merely the textbook fact that importance sampling
works when you already know the optimal proposal.  Here h is UNKNOWN and is
learned by a neural network, exactly as the equilibrium method learns q(.|beta_j)
at each anchor temperature.

Parametrisation
---------------
We learn a scalar field  log h_phi(x)  (a network on configurations) and build
the proposal process from it:

    w^phi_{x->y} = h_phi(y) e^{-s} w_{x->y} / h_phi(x),
    R^phi(x)     = sum_y w^phi_{x->y}.

ANY strictly positive h gives a valid jump process, so the estimator stays
analytic and asymptotically unbiased for any network -- the network only
controls the VARIANCE.  Perfect training recovers the Doob process.

Variational loss (the key simplification)
-----------------------------------------
Minimise KL(q_phi || p_s) where p_s(omega) ∝ p_0(omega) e^{-s K(omega)}:

    F(omega) = log q_phi(omega) - log p_0(omega) + s K(omega),
    E_q[F] >= -t theta_t(s)   (equality iff q_phi is the Doob process)

Writing out both path densities, the jump-rate logs and the tilt term CANCEL:

    log q_phi - log p_0 + sK
        = log h_phi(x_T) - log h_phi(x_0) - INT_0^t [ R^phi(x_tau) - escape(x_tau) ] dtau

Derivation: log w^phi_{x->y} = log h(y) - log h(x) - s + log w_{x->y}, so summing
over jumps the h-terms TELESCOPE to the boundary term, the -s terms give -sK
(cancelling the +sK in F), the bare-rate logs cancel against log p_0, and the
survival terms leave -INT (R^phi - escape).  Note the MINUS on the integral.

so the loss involves only a boundary term and a time integral -- no explicit K.
It is an upper bound on -t*theta_t(s), i.e. exactly the dynamical analogue of
the VAN free-energy bound, and its gap is the KL divergence to the optimal
(Doob) proposal.

Gradients use the score-function estimator with a batch-mean baseline, since
the path measure itself depends on phi:

    grad L = E_q[ grad F ] + E_q[ (F - b) grad log q_phi ].

Scaling note
------------
Only the network is evaluated on configurations; the physics (which sites may
flip, at what bare rate) comes from the local KCM rules.  Evaluating R^phi(x)
needs h_phi on the <= L neighbours of x, so a step costs O(B * L) network
evaluations -- no enumeration of the state space is required.
"""

import numpy as np
import torch
import torch.nn as nn


# ----------------------------------------------------------------------
#  Vectorised KCM rules on bit-packed configurations (torch, batched)
# ----------------------------------------------------------------------
class KCMRules:
    """Batched flip rates for FA / East with site 0 pinned up."""

    def __init__(self, L, model="FA", c=0.5, device="cpu"):
        assert model in ("FA", "East")
        self.L, self.model, self.c = L, model, float(c)
        self.device = device

    def facilitation(self, n):
        """n: (B, L) float 0/1  ->  f: (B, L) float."""
        left = torch.zeros_like(n)
        left[:, 1:] = n[:, :-1]
        if self.model == "East":
            return left
        right = torch.zeros_like(n)
        right[:, :-1] = n[:, 1:]
        return left + right

    def rates(self, n):
        """Bare flip rate of every site.  Site 0 is pinned (rate 0)."""
        f = self.facilitation(n)
        up = self.c * (1.0 - n)          # 0 -> 1
        down = (1.0 - self.c) * n        # 1 -> 0
        r = f * (up + down)
        r[:, 0] = 0.0
        return r                          # (B, L)

    def neighbours(self, n):
        """All single-flip neighbours: (B, L, L) with site i flipped in slot i."""
        B, L = n.shape
        nb = n.unsqueeze(1).expand(B, L, L).clone()
        idx = torch.arange(L, device=n.device)
        nb[:, idx, idx] = 1.0 - nb[:, idx, idx]
        return nb


# ----------------------------------------------------------------------
#  Network:  configuration -> log h
# ----------------------------------------------------------------------
class LogHNet(nn.Module):
    """
    Small residual MLP on the spin configuration.  A single network serves all
    anchors via an anchor embedding, mirroring the multi-temperature model in
    the equilibrium code (one shared trunk, per-anchor conditioning).
    """

    def __init__(self, L, n_anchors, width=256, depth=4):
        super().__init__()
        self.L, self.n_anchors = L, n_anchors
        self.emb = nn.Embedding(n_anchors, width)
        self.inp = nn.Linear(L, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                          nn.SiLU(), nn.Linear(width, width))
            for _ in range(depth)])
        self.out = nn.Linear(width, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, n, a_idx):
        """n: (..., L) float;  a_idx: (...) long  ->  log h: (...)"""
        shape = n.shape[:-1]
        flat = n.reshape(-1, self.L)
        ai = a_idx.reshape(-1)
        h = self.inp(2.0 * flat - 1.0) + self.emb(ai)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h).reshape(shape)


# ----------------------------------------------------------------------
#  Batched simulation of the learned proposal
# ----------------------------------------------------------------------
def simulate(net, rules, a_idx, s, t, B, device, max_steps=4000,
             record=True, generator=None):
    """
    Simulate B trajectories of the h_phi-tilted process at one anchor.

    Returns a dict of tensors describing each path.  Everything needed later is
    recorded so that log-densities can be RECOMPUTED differentiably (for the
    loss) or under a different anchor (for the mixture denominator).
    """
    L = rules.L
    n = torch.zeros(B, L, device=device)
    n[:, 0] = 1.0                                   # x0: only site 0 up
    tcur = torch.zeros(B, device=device)
    alive = torch.ones(B, dtype=torch.bool, device=device)

    states, taus, jumps, steps_alive = [], [], [], []
    K = torch.zeros(B, device=device)
    A = torch.zeros(B, device=device)
    lp0 = torch.zeros(B, device=device)

    ai_col = a_idx.expand(B) if a_idx.dim() == 0 else a_idx

    with torch.no_grad():
        for _ in range(max_steps):
            if not alive.any():
                break
            bare = rules.rates(n)                       # (B, L)
            esc = bare.sum(-1)                          # (B,)
            nb = rules.neighbours(n)                    # (B, L, L)
            lh_x = net(n, ai_col)                       # (B,)
            lh_y = net(nb, ai_col.unsqueeze(-1).expand(B, L))   # (B, L)
            w = bare * torch.exp(lh_y - lh_x.unsqueeze(-1) - s)  # (B, L)
            R = w.sum(-1)

            u = torch.rand(B, device=device, generator=generator).clamp_min(1e-12)
            tau = torch.where(R > 0, -torch.log(u) / R.clamp_min(1e-30),
                              torch.full_like(R, float("inf")))
            rem = t - tcur
            ends = (~alive) | (tau >= rem)
            dt = torch.where(ends, rem, tau).clamp_min(0.0)
            dt = torch.where(alive, dt, torch.zeros_like(dt))

            A += esc * dt
            lp0 += -esc * dt

            # choose a jump for the survivors
            p = torch.where(R.unsqueeze(-1) > 0, w / R.clamp_min(1e-30).unsqueeze(-1),
                            torch.zeros_like(w))
            jump_now = alive & (~ends)
            j = torch.zeros(B, dtype=torch.long, device=device)
            if jump_now.any():
                pj = p[jump_now]
                pj = pj / pj.sum(-1, keepdim=True).clamp_min(1e-30)
                j[jump_now] = torch.multinomial(pj, 1, generator=generator).squeeze(-1)

            if record:
                states.append(n.clone())
                taus.append(dt)
                jumps.append(torch.where(jump_now, j, torch.full_like(j, -1)))
                steps_alive.append(alive.clone())

            # apply the jump
            if jump_now.any():
                lp0[jump_now] += torch.log(
                    bare[jump_now].gather(1, j[jump_now, None]).squeeze(1).clamp_min(1e-30))
                nn_ = n[jump_now].clone()
                rows = torch.arange(nn_.shape[0], device=device)
                nn_[rows, j[jump_now]] = 1.0 - nn_[rows, j[jump_now]]
                n[jump_now] = nn_
                K[jump_now] += 1.0

            tcur = tcur + dt
            alive = alive & (~ends)

    return {"states": torch.stack(states), "taus": torch.stack(taus),
            "jumps": torch.stack(jumps), "alive": torch.stack(steps_alive),
            "x0": torch.zeros(B, L, device=device).index_fill_(
                1, torch.tensor([0], device=device), 1.0),
            "xT": n.clone(), "K": K, "A": A, "lp0": lp0}


def path_scores(net, rules, path, a_idx, s, chunk=4, need_logq=True,
                need_integral=True):
    """
    ONE pass over the recorded path computing both quantities that the loss and
    the estimator need:
        logq   = log q_phi(omega)                       (path log-density)
        integ  = INT_0^t [ R^phi(x_tau) - escape(x_tau) ] dtau
    They share every network evaluation, so computing them together halves both
    memory and time versus two separate passes.
    """
    S, B, L = path["states"].shape
    dev = path["states"].device
    logq = torch.zeros(B, device=dev)
    integ = torch.zeros(B, device=dev)
    for a in range(0, S, chunk):
        b = min(a + chunk, S)
        st = path["states"][a:b]; tau = path["taus"][a:b]
        jmp = path["jumps"][a:b]; alive = path["alive"][a:b].float()
        sB = st.shape[0] * B
        flat = st.reshape(sB, L)
        ai = torch.full((sB,), int(a_idx), dtype=torch.long, device=dev)
        bare = rules.rates(flat)
        nb = rules.neighbours(flat)
        lh_x = net(flat, ai)
        lh_y = net(nb, ai.unsqueeze(-1).expand(sB, L))
        logw = torch.log(bare.clamp_min(1e-30)) + (lh_y - lh_x.unsqueeze(-1) - s)
        logw = torch.where(bare > 0, logw, torch.full_like(logw, -1e30))
        w = torch.where(bare > 0, torch.exp(logw), torch.zeros_like(logw))
        R = w.sum(-1).reshape(st.shape[0], B)
        if need_integral:
            esc = bare.sum(-1).reshape(st.shape[0], B)
            integ = integ + ((R - esc) * tau * alive).sum(0)
        if need_logq:
            lw = logw.reshape(st.shape[0], B, L)
            picked = torch.gather(lw, 2, jmp.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            c = -R * tau + torch.where(jmp >= 0, picked, torch.zeros_like(picked))
            logq = logq + (c * alive).sum(0)
    return logq, integ


def path_logq(net, rules, path, a_idx, s, chunk=4):
    return path_scores(net, rules, path, a_idx, s, chunk,
                       need_logq=True, need_integral=False)[0]


def path_escape_integral(net, rules, path, a_idx, s, chunk=4):
    return path_scores(net, rules, path, a_idx, s, chunk,
                       need_logq=False, need_integral=True)[1]


def boundary_term(net, rules, path, a_idx, s):
    """log h(x_T) - log h(x_0), differentiable (endpoints recorded by simulate)."""
    dev = path["xT"].device
    B = path["xT"].shape[0]
    ai = torch.full((B,), int(a_idx), dtype=torch.long, device=dev)
    return net(path["xT"], ai) - net(path["x0"], ai)
