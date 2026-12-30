"""
One-node crude-storage planet and its exact solver.

Planner (= competitive storage equilibrium, Williams & Wright 1991; Deaton &
Laroque 1992), weekly, in units of the normal stock level (s = 1 is normal):

    supply_t   = d + m(w) + x_t          d one week of demand, m seasonal imbalance,
                                          x_t AR(1) shock (Rouwenhorst grid)
    demand_t   = d p_t^(-eps)            isoelastic net demand; normal price = 1
    a_t        = s_t + supply_t          availability
    s_{t+1}    = a_t - demand_t,         kappa_lo <= s_{t+1} <= kappa_hi
    holding    mc(s') = h0 + h1 max(0, (s' - kappa_knee)/(kappa_hi - kappa_knee))^2

Equilibrium (Euler with bounds):
    p_t = beta E_t[p_{t+1}] - mc(s_{t+1})      if kappa_lo < s_{t+1} < kappa_hi
    p_t >= ...  at tank bottoms,  p_t <= ...  at capacity.
The price p_t is the dual of the balance and equals the storage costate dV/da.

Solved by the endogenous-grid method on the 52-week cycle, iterating whole
years until the price function stops changing.  This is the exact reference
for the neural-cuts critic (Gate B).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, Optional

import numpy as np
import pandas as pd

P_CAP = 20.0                       # choke price (x normal) when demand cannot be met
P_FLOOR = 1e-3


@dataclass
class Theta:
    eps: float
    h0: float
    h1: float
    kappa_lo: float
    kappa_knee: float
    kappa_hi: float
    rho: float
    sigma: float
    sigma_obs: float = 0.0     # i.i.d. measurement noise of the weekly stock figure
    m_scale: float = 1.0       # raw seasonal imbalance = m_scale x observed seasonal mean change
    d: float = 0.33
    m: np.ndarray = field(default_factory=lambda: np.zeros(52))
    beta: float = 0.9995

    @property
    def m_eff(self) -> np.ndarray:
        return self.m_scale * self.m

    def to_dict(self) -> Dict:
        out = asdict(self)
        out["m"] = [float(v) for v in self.m]
        return out

    @classmethod
    def from_dict(cls, d: Dict) -> "Theta":
        d = dict(d)
        d["m"] = np.asarray(d["m"], float)
        return cls(**d)


def sample_theta(prior: Dict, rng, d: float, m: np.ndarray, beta: float) -> Theta:
    u = lambda k: rng.uniform(*prior[k])
    lo, hi = prior["eps"]
    kn = u("kappa_knee")
    return Theta(eps=float(np.exp(rng.uniform(np.log(lo), np.log(hi)))), h0=u("h0"), h1=u("h1"),
                 kappa_lo=u("kappa_lo"), kappa_knee=kn, kappa_hi=max(u("kappa_hi"), kn + 0.08),
                 rho=u("rho"), sigma=u("sigma"), sigma_obs=u("sigma_obs"), m_scale=u("m_scale"),
                 d=d, m=m, beta=beta)


def seasonal_imbalance(phys: pd.DataFrame, harmonics: int = 3) -> np.ndarray:
    """m(w): Fourier fit (3 harmonics) of the mean weekly stock change by week of
    year, demeaned so it sums to zero over the year.  Physical data only."""
    g = phys.groupby("woy")["ds"].mean().reindex(range(52)).interpolate().bfill().ffill()
    w = np.arange(52)
    X = [np.ones(52)]
    for k in range(1, harmonics + 1):
        X += [np.cos(2 * np.pi * k * w / 52), np.sin(2 * np.pi * k * w / 52)]
    X = np.column_stack(X)
    b = np.linalg.lstsq(X, g.values, rcond=None)[0]
    fit = X @ b
    return fit - fit.mean()


def rouwenhorst(n: int, rho: float, sigma: float):
    """Grid and transition matrix for x' = rho x + sigma e (Kopecky & Suen 2010)."""
    p = (1 + rho) / 2
    P = np.array([[p, 1 - p], [1 - p, p]])
    for k in range(3, n + 1):
        z = np.zeros((k, k))
        z[:-1, :-1] += p * P
        z[:-1, 1:] += (1 - p) * P
        z[1:, :-1] += (1 - p) * P
        z[1:, 1:] += p * P
        z[1:-1] /= 2
        P = z
    sd = sigma / np.sqrt(1 - rho ** 2)
    grid = np.linspace(-sd * np.sqrt(n - 1), sd * np.sqrt(n - 1), n)
    return grid, P


@dataclass
class Solution:
    theta: Theta
    agrid: np.ndarray          # (n_a,) uniform
    xgrid: np.ndarray          # (n_x,)
    Pi: np.ndarray             # (n_x, n_x)
    P: np.ndarray              # (52, n_x, n_a)  price at availability a
    S: np.ndarray              # (52, n_x, n_a)  end-of-week stock
    cycles: int
    converged: bool

    # ── vectorised evaluation at continuous (a, x) ─────────────────────────
    def _interp(self, F: np.ndarray, w: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
        ag, xg = self.agrid, self.xgrid
        fa = np.clip((a - ag[0]) / (ag[1] - ag[0]), 0, len(ag) - 1 - 1e-9)
        ia = fa.astype(int); ta = fa - ia
        fx = np.clip(np.interp(x, xg, np.arange(len(xg))), 0, len(xg) - 1 - 1e-9)
        ix = fx.astype(int); tx = fx - ix
        f00 = F[w, ix, ia]; f01 = F[w, ix, ia + 1]
        f10 = F[w, ix + 1, ia]; f11 = F[w, ix + 1, ia + 1]
        return (1 - tx) * ((1 - ta) * f00 + ta * f01) + tx * ((1 - ta) * f10 + ta * f11)

    def price(self, w, a, x):
        th = self.theta
        p = self._interp(self.P, w, a, x)
        # outside the grid use the exact boundary rules
        lo, hi = a < self.agrid[0], a > self.agrid[-1]
        if lo.any() or hi.any():
            c_lo = np.maximum(a - th.kappa_lo, 1e-9)
            c_hi = np.maximum(a - th.kappa_hi, 1e-9)
            p = np.where(lo, np.minimum((c_lo / th.d) ** (-1 / th.eps), P_CAP), p)
            p = np.where(hi, np.clip((c_hi / th.d) ** (-1 / th.eps), P_FLOOR, P_CAP), p)
        return p

    def stock_next(self, w, a, x):
        th = self.theta
        return np.clip(self._interp(self.S, w, a, x), th.kappa_lo, np.minimum(th.kappa_hi, a))

    def availability(self, w, s, x):
        th = self.theta
        return s + th.d + th.m_eff[w % 52] + x


def marginal_holding(th: Theta, s: np.ndarray) -> np.ndarray:
    z = np.clip((s - th.kappa_knee) / (th.kappa_hi - th.kappa_knee), 0, None)
    return th.h0 + th.h1 * z ** 2


def solve(th: Theta, n_s: int = 160, n_a: int = 320, n_x: int = 7,
          max_cycles: int = 60, tol: float = 1e-7) -> Solution:
    xg, Pi = rouwenhorst(n_x, th.rho, th.sigma)
    sg = np.linspace(th.kappa_lo, th.kappa_hi, n_s)
    a_lo = th.kappa_lo + th.d * 0.3
    a_hi = th.kappa_hi + th.d * 2.0 + np.max(th.m_eff) + xg[-1]
    ag = np.linspace(a_lo, a_hi, n_a)
    mc = marginal_holding(th, sg)

    def boundary_price(a, s_end):
        c = np.maximum(a - s_end, 1e-12)
        return np.clip((c / th.d) ** (-1 / th.eps), P_FLOOR, P_CAP)

    P = np.ones((52, n_x, n_a))
    S = np.tile(np.clip(ag - th.d, th.kappa_lo, th.kappa_hi), (52, n_x, 1))
    tmp = Solution(th, ag, xg, Pi, P, S, 0, False)
    converged, cyc = False, 0
    for cyc in range(1, max_cycles + 1):
        P_old = P.copy()
        for w in range(51, -1, -1):
            wn = (w + 1) % 52
            # expected next-week price at each end-of-week stock s', per current x_i
            a_next = sg[None, :] + th.d + th.m_eff[wn] + xg[:, None]                     # (n_x', n_s)
            Pn = tmp._interp(P, np.full(a_next.shape, wn), a_next,
                             np.repeat(xg[:, None], n_s, axis=1))                   # (n_x', n_s)
            Ep = th.beta * Pi @ Pn                                                   # (n_x, n_s)
            q = np.clip(Ep - mc[None, :], P_FLOOR, P_CAP)
            c = th.d * q ** (-th.eps)
            a_endo = sg[None, :] + c                                                 # increasing in s'
            for i in range(n_x):
                ae = np.maximum.accumulate(a_endo[i])
                p_int = np.interp(ag, ae, q[i])
                s_int = np.interp(ag, ae, sg)
                below, above = ag < ae[0], ag > ae[-1]
                p_int[below] = boundary_price(ag[below], th.kappa_lo)
                s_int[below] = th.kappa_lo
                p_int[above] = boundary_price(ag[above], th.kappa_hi)
                s_int[above] = th.kappa_hi
                P[w, i] = p_int
                S[w, i] = np.minimum(s_int, ag)
        if np.max(np.abs(P - P_old)) < tol:
            converged = True
            break
    return Solution(th, ag, xg, Pi, P, S, cyc, converged)


# ─────────────────────────────────────────────────────────────────────────────
# Simulation, state inference, forward curve
# ─────────────────────────────────────────────────────────────────────────────

def simulate(sol: Solution, n_weeks: int, rng, s0: float = 1.0, w0: int = 0,
             x0: float = 0.0, n_paths: int = 1) -> Dict[str, np.ndarray]:
    th = sol.theta
    s = np.full(n_paths, s0, float)
    x = np.full(n_paths, x0, float)
    S, Pr, X = np.empty((n_weeks, n_paths)), np.empty((n_weeks, n_paths)), np.empty((n_weeks, n_paths))
    sd_x = th.sigma
    for t in range(n_weeks):
        w = (w0 + t) % 52
        x = th.rho * x + sd_x * rng.standard_normal(n_paths)
        a = sol.availability(w, s, x)
        wv = np.full(n_paths, w)
        Pr[t] = sol.price(wv, a, x)
        s = sol.stock_next(wv, a, x)
        S[t], X[t] = s, x
    return {"s": S, "p": Pr, "x": X}


def infer_x(sol: Solution, w: int, s_prev: float, s_now: float) -> float:
    """Shock x that makes the planner move from s_prev to s_now in week w
    (the policy is increasing in x, so bisection)."""
    lo, hi = sol.xgrid[0] * 1.5, sol.xgrid[-1] * 1.5
    f = lambda x: float(sol.stock_next(np.array([w]), sol.availability(w, np.array([s_prev]), np.array([x])),
                                       np.array([x]))[0]) - s_now
    flo, fhi = f(lo), f(hi)
    if flo >= 0:
        return lo
    if fhi <= 0:
        return hi
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def forward_prices(sol: Solution, s_now: float, x_now: float, w_now: int, week_end: pd.Timestamp,
                   months: list, n_paths: int, horizon: int, seed: int) -> np.ndarray:
    """Planet price of each delivery month: mean simulated price over the weeks
    (by week-ending Friday) that fall in that month.  Returns (len(months),)."""
    rng = np.random.default_rng(seed)
    sim = simulate(sol, horizon, rng, s0=s_now, w0=w_now + 1, x0=x_now, n_paths=n_paths)
    fridays = pd.DatetimeIndex([week_end + pd.Timedelta(weeks=k + 1) for k in range(horizon)])
    per = fridays.to_period("M")
    mean_p = sim["p"].mean(axis=1)
    out = []
    for m in months:
        sel = per == m
        out.append(mean_p[sel].mean() if sel.any() else np.nan)
    return np.array(out)


# ─────────────────────────────────────────────────────────────────────────────
# Moments for the physical calibration
# ─────────────────────────────────────────────────────────────────────────────

def normalise_like_data(s: np.ndarray, years: int = 5) -> np.ndarray:
    ser = pd.Series(s)
    return (ser / ser.rolling(52 * years, min_periods=52 * 3).mean()).values


def stock_moments(s_rel: np.ndarray, woy: np.ndarray) -> Dict[str, float]:
    s = pd.Series(s_rel)
    ok = s.notna()
    s, woy = s[ok].reset_index(drop=True), np.asarray(woy)[ok.values]
    seas = pd.Series(s.values).groupby(woy).mean()
    return {"mean": s.mean(), "sd": s.std(), "ac4": s.autocorr(4), "ac13": s.autocorr(13),
            "ac52": s.autocorr(52), "sd_dchg": s.diff().std(), "seas_amp": seas.max() - seas.min()}
