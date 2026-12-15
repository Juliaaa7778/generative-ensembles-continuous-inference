"""
Train neural anchor proposals and reconstruct theta(s) by analytic reweighting.

Pipeline (mirrors the equilibrium code):
  1. pick anchors by the sqrt(t*chi) rule (chi from the exact generator when
     available, else from a short pilot run);
  2. train ONE shared network with an anchor embedding, minimising the
     variational path bound at every anchor;
  3. cache trajectories from each trained proposal, cross-score them under all
     proposals, and reweight analytically to a grid of target s;
  4. compare against the exact tilted generator.

The estimator code is untouched -- it only needs the (K, lp0, G) arrays.
"""
import os, argparse, time, json
import numpy as np
import torch
from scipy.special import logsumexp

from neural_proposal import (KCMRules, LogHNet, simulate, path_logq,
                             path_scores, boundary_term)


def variational_loss(net, rules, path, a_idx, s):
    """
    F(omega) = log q_phi - log p_0 + sK
             = [log h(x_T) - log h(x_0)] + INT (R^phi - escape) dtau
    E_q[F] >= -t*theta_t(s).  Score-function gradient with a batch baseline.
    """
    logq, integ = path_scores(net, rules, path, a_idx, s)
    bnd = boundary_term(net, rules, path, a_idx, s)            # log h(x_T) - log h(x_0)
    F = bnd - integ
    b = F.detach().mean()
    return (F.mean() + ((F.detach() - b) * logq).mean()), F.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="FA", choices=["FA", "East"])
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--c", type=float, default=0.5)
    ap.add_argument("--t", type=float, default=20.0)
    ap.add_argument("--s_min", type=float, default=-1.0)
    ap.add_argument("--s_max", type=float, default=1.5)
    ap.add_argument("--n_s", type=int, default=41)
    ap.add_argument("--delta", type=float, default=2.5)
    ap.add_argument("--anchors", default="", help="comma list; overrides the rule")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n_per", type=int, default=2000, help="cached traj per anchor")
    ap.add_argument("--eval_batch", type=int, default=500)
    ap.add_argument("--device", default="cuda:5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exact", type=int, default=1)
    ap.add_argument("--out_dir", default="results_neural")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    tag = f"{a.model}_L{a.L}_c{a.c}_t{a.t}"
    dev = a.device if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    print(f"[{tag}] device={dev}", flush=True)

    sg = np.linspace(a.s_min, a.s_max, a.n_s)

    # ---- anchors + exact reference -------------------------------------
    from kcm_model import KCM1D
    from kcm_large import exact_scgf_curve, exact_chi
    from select_anchors2 import select_anchors
    kcm = KCM1D(L=a.L, model=a.model, c=a.c)
    print(f"  sector states = {kcm.n}", flush=True)

    if a.anchors:
        anchors = np.array([float(x) for x in a.anchors.split(",")])
    else:
        t0 = time.time()
        sc = np.linspace(a.s_min, a.s_max, 21)
        chi = exact_chi(kcm, sc, a.t)
        anchors = select_anchors(sc, np.abs(chi), t=a.t, delta=a.delta)
        print(f"  anchors ({time.time()-t0:.0f}s): {np.round(anchors,3)}", flush=True)
    J = len(anchors)

    th_ex = None
    if a.exact:
        t0 = time.time()
        th_ex = exact_scgf_curve(kcm, sg, a.t)
        print(f"  exact theta_t ({a.n_s} pts): {time.time()-t0:.0f}s", flush=True)

    # ---- train ----------------------------------------------------------
    rules = KCMRules(a.L, a.model, a.c, dev)
    net = LogHNet(a.L, J, width=a.width, depth=a.depth).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)

    print(f"  training {sum(p.numel() for p in net.parameters())/1e3:.0f}k params, "
          f"{a.steps} steps, batch {a.batch}", flush=True)
    t0 = time.time()
    hist = []
    for step in range(a.steps):
        j = step % J
        s_j = float(anchors[j])
        path = simulate(net, rules, torch.tensor(j, device=dev), s_j, a.t,
                        a.batch, dev)
        loss, F = variational_loss(net, rules, path, j, s_j)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        # variational bound: -F/t >= ... <= theta_t(s_j)
        bound = -F.mean().item() / a.t
        hist.append((step, j, s_j, bound))
        if step % 100 == 0 or step == a.steps - 1:
            ref = ""
            if th_ex is not None:
                ref = f" (exact {np.interp(s_j, sg, th_ex):.5f})"
            print(f"    step {step:5d} anchor {j} s={s_j:+.3f} "
                  f"bound={bound:.5f}{ref}  {time.time()-t0:.0f}s", flush=True)
    print(f"  training done: {time.time()-t0:.0f}s", flush=True)
    torch.save({"state": net.state_dict(), "anchors": anchors,
                "args": vars(a)}, os.path.join(a.out_dir, f"net_{tag}.pt"))

    # ---- cache trajectories + cross-score --------------------------------
    t0 = time.time()
    Ks, LP0s, orig, Gs = [], [], [], []
    net.eval()
    for j in range(J):
        s_j = float(anchors[j])
        done = 0
        while done < a.n_per:
            B = min(a.eval_batch, a.n_per - done)
            path = simulate(net, rules, torch.tensor(j, device=dev), s_j,
                            a.t, B, dev)
            with torch.no_grad():
                G = torch.stack([path_logq(net, rules, path, jj,
                                           float(anchors[jj])) for jj in range(J)], 1)
            Ks.append(path["K"].cpu().numpy())
            LP0s.append(path["lp0"].cpu().numpy())
            Gs.append(G.cpu().numpy())
            orig.append(np.full(B, j))
            done += B
        print(f"    cached anchor {j+1}/{J}  ({time.time()-t0:.0f}s)", flush=True)
    K = np.concatenate(Ks); lp0 = np.concatenate(LP0s)
    G = np.concatenate(Gs, 0); origin = np.concatenate(orig)
    M = len(K)
    print(f"  pool {M} trajectories ({time.time()-t0:.0f}s)", flush=True)

    # ---- reweight --------------------------------------------------------
    def estimate(log_alpha, sel=None):
        idx = slice(None) if sel is None else sel
        lq = logsumexp(G[idx] + log_alpha[None, :], axis=1)
        th = np.empty(len(sg)); es = np.empty(len(sg))
        for i, s in enumerate(sg):
            lw = (lp0[idx] - s * K[idx]) - lq
            th[i] = (logsumexp(lw) - np.log(len(lw))) / a.t
            lt = lw - logsumexp(lw)
            es[i] = np.exp(-logsumexp(2 * lt))
        return th, es

    frac = np.bincount(origin, minlength=J) / M
    th_det, ess_det = estimate(np.log(np.clip(frac, 1e-300, None)))
    th_uni, ess_uni = estimate(np.full(J, -np.log(J)))

    hdr = "# s theta_det theta_uni ESS_det ESS_uni N"
    cols = [sg, th_det, th_uni, ess_det, ess_uni, np.full(len(sg), M)]
    if th_ex is not None:
        scale = max(np.max(np.abs(th_ex)), 1e-12)
        hdr = "# s theta_exact theta_det theta_uni relerr_det relerr_uni ESS_det ESS_uni N"
        cols = [sg, th_ex, th_det, th_uni,
                np.abs(th_det - th_ex) / scale, np.abs(th_uni - th_ex) / scale,
                ess_det, ess_uni, np.full(len(sg), M)]
    out = os.path.join(a.out_dir, f"scgf_neural_{tag}.txt")
    np.savetxt(out, np.column_stack(cols), header=hdr[2:], fmt="%.10g")
    np.savetxt(os.path.join(a.out_dir, f"anchors_{tag}.txt"), anchors, fmt="%.5f")
    with open(os.path.join(a.out_dir, f"trainlog_{tag}.json"), "w") as f:
        json.dump(hist, f)

    print(f"\n=== {tag} (neural proposals) ===", flush=True)
    if th_ex is not None:
        r = np.abs(th_det - th_ex) / scale
        ru = np.abs(th_uni - th_ex) / scale
        print(f"  determ. mix : median {np.median(r):.3e}  worst {r.max():.3e}  "
              f"minESS/N {(ess_det/M).min():.4f}")
        print(f"  uniform mix : median {np.median(ru):.3e}  worst {ru.max():.3e}  "
              f"minESS/N {(ess_uni/M).min():.4f}")
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
