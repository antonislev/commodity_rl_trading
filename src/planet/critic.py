"""
Neural costate critic trained by costate TD (SPEC section 7), one-node crude planet.

The critic outputs the slope W'(s') of the post-decision value on K knots over
[kappa_lo, kappa_hi], positive and decreasing in s' by construction, so W is
concave (the 1-D dual of SPEC's cuts form, which also gives a concave W).
Design change v2 (planet/TRIALS.md): the SPEC's softmin cuts trained a smoothed
slope while the solver used the hard active cut; on one planet the TD loss went
to ~0 while prices stayed ~1 price-s.d. from the exact solution.  Here the loss
trains exactly the slope the solver uses.  There is no
actor: the action is the exact solution of the one-week problem

  max_{kappa_lo <= s' <= kappa_hi}  U(a - s') - H(s') + W(s'),

found by bisection on its first-order condition U'(a - s') + mc(s') = W'(s')
(monotone because U and W are concave and mc is increasing).  The node price is
p = U'(c), which by the envelope theorem is also the storage costate dV/ds.

Learning rule (costate TD): the slope of W at the chosen s' is regressed on
beta E[p'], the next week's price under a slowly-moving target critic.  The
expectation over the 7 next Rouwenhorst states is exact, so the target has no
sampling noise.  No backpropagation through the solver.

The critic is amortised over a pool of planets drawn from the prior: one
network for every plausible planet.  Gate B compares its prices with the exact
endogenous-grid solution (src/planet/model.py) on held-out planets.
"""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from src.planet import model as M

P_CAP, P_FLOOR = M.P_CAP, M.P_FLOOR
THETA_KEYS = ["eps", "h0", "h1", "kappa_lo", "kappa_knee", "kappa_hi", "rho", "sigma", "m_scale", "d"]


class PlanetPool:
    """Tensors for a pool of planets: parameters, seasonal imbalance, shock grid
    and transition matrix (Rouwenhorst, as in the exact solver)."""

    def __init__(self, thetas: List[M.Theta], n_x: int, device):
        self.n = len(thetas)
        self.n_x = n_x
        f = lambda k: torch.tensor([getattr(t, k) for t in thetas], dtype=torch.float32, device=device)
        self.p = {k: f(k) for k in THETA_KEYS + ["beta"]}
        self.m = torch.tensor(np.stack([t.m_eff for t in thetas]), dtype=torch.float32, device=device)   # (n, 52)
        grids, Pis = zip(*[M.rouwenhorst(n_x, t.rho, t.sigma) for t in thetas])
        self.xg = torch.tensor(np.stack(grids), dtype=torch.float32, device=device)                     # (n, n_x)
        self.Pi = torch.tensor(np.stack(Pis), dtype=torch.float32, device=device)                       # (n, n_x, n_x)
        sdx = np.array([t.sigma / math.sqrt(1 - t.rho ** 2) for t in thetas])
        self.sdx = torch.tensor(sdx, dtype=torch.float32, device=device)
        # fixed normalisation of the theta features (prior ranges)
        raw = torch.stack([torch.log(self.p["eps"]), self.p["h0"] * 1e3, self.p["h1"] * 1e2, self.p["kappa_lo"],
                           self.p["kappa_knee"], self.p["kappa_hi"], self.p["rho"] * 10 - 9,
                           self.p["sigma"] * 1e2, self.p["m_scale"], self.p["d"] * 3], dim=1)
        self.theta_feat = raw.float()


class CostateNet(nn.Module):
    """Monotone costate network: W'(s') on K knots spread over [kappa_lo, kappa_hi],
    positive and decreasing in s' by construction (so W is concave), linear between
    knots.  slope_K = softplus(o_0);  slope_k = slope_{k+1} + softplus(o_k) * scale."""

    def __init__(self, n_in: int, hidden=(256, 256, 256), n_knots: int = 32):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_knots)
        self.K = n_knots

    def forward(self, feat):
        o = self.head(self.body(feat))
        base = nn.functional.softplus(o[:, :1] + 0.5)                       # slope at capacity
        inc = nn.functional.softplus(o[:, 1:] - 2.0) * 0.25                  # increments going left
        tail = torch.flip(torch.cumsum(torch.flip(inc, [1]), 1), [1])         # sum_{j>=k}
        return torch.cat([base + tail, base], dim=1)                          # (B, K) decreasing


def slope_at(knots, sp, lo, hi):
    """Linear interpolation of the knot slopes at s' (clamped to the end knots)."""
    K = knots.shape[1]
    u = torch.clamp((sp - lo[:, None]) / (hi - lo)[:, None], 0, 1) * (K - 1)   # (B, G)
    i0 = torch.clamp(u.floor().long(), max=K - 2)
    t = u - i0
    k0 = torch.gather(knots, 1, i0); k1 = torch.gather(knots, 1, i0 + 1)
    return (1 - t) * k0 + t * k1


def features(pool: PlanetPool, idx, w, xi):
    """(B, F) float features: season, shock (index and standardised), theta."""
    wf = (w.float() + 0.5) / 52 * 2 * math.pi
    x = pool.xg[idx, xi]
    f = torch.stack([torch.sin(wf), torch.cos(wf), torch.sin(2 * wf), torch.cos(2 * wf),
                     (x / pool.sdx[idx]), xi.float() / (pool.n_x - 1) * 2 - 1], dim=1)
    return torch.cat([f, pool.theta_feat[idx]], dim=1)


def u_prime(c, d, eps):
    return torch.clamp((torch.clamp(c, min=1e-9) / d) ** (-1.0 / eps), P_FLOOR, P_CAP)


def mc(pool, idx, s):
    p = pool.p
    z = torch.clamp((s - p["kappa_knee"][idx]) / (p["kappa_hi"][idx] - p["kappa_knee"][idx]), min=0)
    return p["h0"][idx] + p["h1"][idx] * z ** 2


@torch.no_grad()
def solve_stage(net, pool, idx, s, w, xi, passes: int = 4, G: int = 48):
    """Exact one-week problem given the critic (hard minimum).  Returns s', p.

    The first-order condition f(s') = U'(a-s') + mc(s') - W'(s') is increasing in
    s'; its root is bracketed by evaluating f on G points at once and refining the
    bracket ``passes`` times (width shrinks by G per pass: 48^4 ~ 5e6), which needs
    far fewer GPU kernel launches than bisection."""
    p = pool.p
    d, eps = p["d"][idx], p["eps"][idx]
    lo_b, hi_b = p["kappa_lo"][idx], p["kappa_hi"][idx]
    a = s + d + pool.m[idx, w % 52] + pool.xg[idx, xi]
    knots = net(features(pool, idx, w % 52, xi))
    hi = torch.minimum(hi_b, a - d * P_CAP ** (-eps))           # keep c >= demand at the choke price
    lo = torch.minimum(lo_b, hi)
    h0, h1 = p["h0"][idx][:, None], p["h1"][idx][:, None]
    kn, kh = p["kappa_knee"][idx][:, None], p["kappa_hi"][idx][:, None]
    A, Dm, E = a[:, None], d[:, None], eps[:, None]

    def f(sp):                                                  # sp: (B, G)
        up = torch.clamp((torch.clamp(A - sp, min=1e-9) / Dm) ** (-1.0 / E), P_FLOOR, P_CAP)
        z = torch.clamp((sp - kn) / (kh - kn), min=0)
        return up + h0 + h1 * z ** 2 - slope_at(knots, sp, lo_b, hi_b)

    ends = f(torch.stack([lo, hi], 1))
    L, H = lo.clone(), hi.clone()
    u = torch.linspace(0, 1, G, device=a.device)
    for _ in range(passes):
        grid = L[:, None] + (H - L)[:, None] * u[None, :]
        pos = f(grid) > 0                                        # monotone: False ... True
        j = torch.clamp(pos.int().argmax(1), min=1)              # first True
        j = torch.where(pos.any(1), j, torch.full_like(j, G - 1))
        L, H = grid.gather(1, (j - 1)[:, None]).squeeze(1), grid.gather(1, j[:, None]).squeeze(1)
    sp = 0.5 * (L + H)
    sp = torch.where(ends[:, 0] >= 0, lo, sp)
    sp = torch.where(ends[:, 1] <= 0, hi, sp)
    price = u_prime(a - sp, d, eps)
    # a below tank bottoms: nothing can be released, price at the cap (as in the exact solver)
    price = torch.where(a - lo_b <= 0, torch.full_like(price, P_CAP), price)
    return sp, price


def train(pool: PlanetPool, cfg: Dict, device, steps: int, log_every: int = 2000, seed: int = 0,
          callback=None):
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    cc = cfg["critic"]
    n_feat = 6 + pool.theta_feat.shape[1]
    net = CostateNet(n_feat, tuple(cc["hidden"]), cc["n_knots"]).to(device)
    tgt = CostateNet(n_feat, tuple(cc["hidden"]), cc["n_knots"]).to(device)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=cc["lr"], weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    B = cc["batch"]
    Bw = B // 2
    walk = _fresh(pool, Bw, device, rng)                        # visited states (rollouts)
    hist = []
    for step in range(1, steps + 1):
        fresh = _fresh(pool, B - Bw, device, rng)
        idx = torch.cat([walk["idx"], fresh["idx"]]); s = torch.cat([walk["s"], fresh["s"]])
        w = torch.cat([walk["w"], fresh["w"]]); xi = torch.cat([walk["xi"], fresh["xi"]])
        sp, price = solve_stage(net, pool, idx, s, w, xi)
        # exact expectation over the next shock state, target critic
        with torch.no_grad():
            nx = pool.n_x
            idx_r = idx.repeat_interleave(nx); sp_r = sp.repeat_interleave(nx)
            w_r = (w + 1).repeat_interleave(nx); xi_r = torch.arange(nx, device=device).repeat(len(idx))
            _, p_next = solve_stage(tgt, pool, idx_r, sp_r, w_r, xi_r)
            probs = pool.Pi[idx, xi]                              # (B, n_x)
            target = pool.p["beta"][idx] * (probs * p_next.view(-1, nx)).sum(1)
        knots = net(features(pool, idx, w % 52, xi))
        slope = slope_at(knots, sp[:, None], pool.p["kappa_lo"][idx], pool.p["kappa_hi"][idx]).squeeze(1)
        loss = nn.functional.huber_loss(slope / 0.1, target / 0.1, delta=1.0)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for pt, pn in zip(tgt.parameters(), net.parameters()):
                pt.mul_(1 - cc["tau"]).add_(cc["tau"] * pn)
            # advance the walkers one week; re-draw 1 in 260 of them
            nxt = torch.multinomial(probs[:Bw], 1, generator=rng).squeeze(1)
            walk = {"idx": walk["idx"], "s": sp[:Bw], "w": (walk["w"] + 1) % 52, "xi": nxt}
            reset = torch.rand(Bw, device=device, generator=rng) < 1 / 260
            if reset.any():
                f2 = _fresh(pool, int(reset.sum()), device, rng)
                for k in walk:
                    walk[k] = walk[k].clone(); walk[k][reset] = f2[k]
        if step % log_every == 0:
            hist.append({"step": step, "loss": float(loss)})
            if callback:
                callback(step, net, hist[-1])
    return net, hist


def _fresh(pool, n, device, rng):
    idx = torch.randint(0, pool.n, (n,), device=device, generator=rng)
    lo, hi = pool.p["kappa_lo"][idx], pool.p["kappa_hi"][idx]
    s = lo + (hi - lo) * torch.rand(n, device=device, generator=rng, dtype=torch.float32)
    w = torch.randint(0, 52, (n,), device=device, generator=rng)
    xi = torch.randint(0, pool.n_x, (n,), device=device, generator=rng)
    return {"idx": idx, "s": s, "w": w, "xi": xi}
