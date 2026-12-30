"""Planet agent (crude): holdout lock, exact solver, critic stage solver."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from src.planet import model as M
from src.planet.data import HoldoutLocked, PlanetData

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _theta():
    m = np.sin(np.arange(52) / 52 * 2 * np.pi) * 0.005
    return M.Theta(eps=1.0, h0=0.0015, h1=0.02, kappa_lo=0.7, kappa_knee=1.15, kappa_hi=1.45,
                   rho=0.95, sigma=0.008, sigma_obs=0.004, m_scale=1.5, d=0.33, m=m - m.mean())


def test_holdout_locked():
    D = PlanetData(ROOT)
    D.physical("2018-12-31")                                   # allowed
    with pytest.raises(HoldoutLocked):
        D.physical("2019-01-10")
    with pytest.raises(HoldoutLocked):
        D.market_curve(pd.DatetimeIndex(["2019-03-01"]))


def test_physical_panel_is_causal():
    D = PlanetData(ROOT)
    a = D.physical("2018-12-31").loc[:"2010-12-31"]
    b = D.physical("2010-12-31")
    pd.testing.assert_frame_equal(a, b)


def test_exact_solver_euler_and_bounds():
    th = _theta()
    sol = M.solve(th)
    assert sol.converged
    rng = np.random.default_rng(0)
    w = rng.integers(0, 51, 400); xi = rng.integers(0, len(sol.xgrid), 400)
    x = sol.xgrid[xi]
    a = rng.uniform(th.kappa_lo + 0.25, th.kappa_hi + 0.25, 400)
    p = sol.price(w, a, x); s1 = sol.stock_next(w, a, x)
    assert np.all(s1 >= th.kappa_lo - 1e-12) and np.all(s1 <= th.kappa_hi + 1e-12)
    Ep = np.zeros(400)
    for j, xj in enumerate(sol.xgrid):
        Ep += sol.Pi[xi, j] * sol.price(w + 1, sol.availability(w + 1, s1, np.full(400, xj)), np.full(400, xj))
    res = p - (th.beta * Ep - M.marginal_holding(th, s1))
    inner = (s1 > th.kappa_lo + 1e-6) & (s1 < th.kappa_hi - 1e-6)
    assert np.abs(res[inner]).max() < 1e-3
    assert np.all(res[~inner & (s1 <= th.kappa_lo + 1e-6)] > -1e-3)   # at bottoms: price above storage value


def test_price_falls_with_stock():
    sol = M.solve(_theta())
    a = np.linspace(1.0, 1.7, 50)
    p = sol.price(np.full(50, 10), a, np.zeros(50))
    assert np.all(np.diff(p) <= 1e-9)


def test_infer_x_recovers_shock():
    sol = M.solve(_theta())
    for x_true in (-0.05, 0.0, 0.04):
        s_prev, w = 1.0, 20
        a = sol.availability(w, np.array([s_prev]), np.array([x_true]))
        s_now = float(sol.stock_next(np.array([w]), a, np.array([x_true]))[0])
        assert abs(M.infer_x(sol, w, s_prev, s_now) - x_true) < 2e-3


def test_critic_stage_solver_matches_exact_with_exact_costate():
    """Feed the stage solver the exact costate (beta E p') on its knots: its prices
    must reproduce the exact solution, so any Gate B error is the learner's."""
    torch = pytest.importorskip("torch")
    from src.planet import critic as C
    th = _theta()
    sol = M.solve(th)
    pool = C.PlanetPool([th], len(sol.xgrid), torch.device("cpu"))
    K = 256
    knots_s = np.linspace(th.kappa_lo, th.kappa_hi, K)

    rng = np.random.default_rng(1)
    n = 200
    w = rng.integers(0, 51, n); xi = rng.integers(0, len(sol.xgrid), n)
    s = rng.uniform(0.8, 1.3, n)
    slopes = np.zeros((n, K))
    for j, xj in enumerate(sol.xgrid):
        wn = np.repeat(w + 1, K).reshape(n, K)
        an = knots_s[None, :] + th.d + th.m_eff[(w + 1) % 52][:, None] + xj
        slopes += sol.Pi[xi, j][:, None] * sol.price(wn.ravel(), an.ravel(), np.full(n * K, xj)).reshape(n, K)
    slopes *= th.beta
    feats = None
    net = lambda f: torch.tensor(slopes, dtype=torch.float32)
    C_features = C.features
    C.features = lambda *a, **k: feats
    try:
        T = lambda v, dt=torch.float32: torch.tensor(v, dtype=dt)
        sp, p = C.solve_stage(net, pool, T(np.zeros(n), torch.long), T(s), T(w, torch.long), T(xi, torch.long))
    finally:
        C.features = C_features
    a = sol.availability(w, s, sol.xgrid[xi])
    p_exact = sol.price(w, a, sol.xgrid[xi])
    assert np.median(np.abs(p.numpy() - p_exact)) < 2e-3
