"""
Physical calibration of the planet by approximate Bayesian computation (ABC,
rejection): draw planets from the prior, solve each exactly, simulate its stock
path, and keep the ``n_keep`` draws whose stock moments are closest to the
data.  Only physical data (EIA weekly stocks) enter; no prices.

Distance = sum_k ((m_k(sim) - m_k(data)) / se_k)^2, with se_k from a moving-block
bootstrap (52-week blocks) of the data moments.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import numpy as np
import pandas as pd

from src.planet import model as M

MOMENTS = ["mean", "sd", "ac4", "ac13", "ac52", "sd_dchg", "seas_amp"]


def data_moments(phys: pd.DataFrame, n_boot: int = 300, block: int = 52, seed: int = 0):
    s, woy = phys["s"].values, phys["woy"].values
    m = M.stock_moments(s, woy)
    rng = np.random.default_rng(seed)
    n = len(s)
    boots = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block, int(np.ceil(n / block)))
        idx = np.concatenate([np.arange(a, a + block) for a in starts])[:n]
        boots.append(M.stock_moments(s[idx], woy[idx]))
    se = pd.DataFrame(boots).std()
    return pd.Series(m)[MOMENTS], se[MOMENTS]


def _eval(args):
    th_dict, grid, sim_years, seed = args
    th = M.Theta.from_dict(th_dict)
    try:
        sol = M.solve(th, **grid)
        sim = M.simulate(sol, 52 * sim_years, np.random.default_rng(seed))
        s_obs = sim["s"][:, 0] + th.sigma_obs * np.random.default_rng(seed + 1).standard_normal(len(sim["s"]))
        s = M.normalise_like_data(s_obs)
        mom = M.stock_moments(s, np.arange(len(s)) % 52)
        return {**{k: float(mom[k]) for k in MOMENTS}, "converged": sol.converged}
    except Exception as e:                                   # pragma: no cover
        return {"error": repr(e)}


def abc(phys: pd.DataFrame, cfg: Dict, seed: int = 0, workers: int = 14) -> Dict:
    mc, cc = cfg["model"], cfg["calibration"]
    rng = np.random.default_rng(seed)
    d = float(phys["d"].iloc[-156:].mean())                  # current normal: last 3 years
    m = M.seasonal_imbalance(phys)
    thetas = [M.sample_theta(mc["prior"], rng, d, m, mc["beta"]) for _ in range(cc["n_draws"])]
    grid = {k: mc["grid"][k] for k in ("n_s", "n_a", "n_x", "max_cycles", "tol")}
    jobs = [(t.to_dict(), grid, cc["sim_years"], seed * 100000 + i) for i, t in enumerate(thetas)]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_eval, jobs, chunksize=4))
    target, se = data_moments(phys)
    rows = []
    for t, r in zip(thetas, res):
        if "error" in r or not r.get("converged", False):
            continue
        dist = float(sum(((r[k] - target[k]) / se[k]) ** 2 for k in MOMENTS))
        rows.append({"dist": dist, **{f"sim_{k}": r[k] for k in MOMENTS}, "theta": t.to_dict()})
    rows.sort(key=lambda r: r["dist"])
    keep = rows[:cc["n_keep"]]
    return {"target": target.to_dict(), "se": se.to_dict(), "n_valid": len(rows),
            "kept": keep, "dist_all": [r["dist"] for r in rows]}
