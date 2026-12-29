"""
Performance statistics for the final results chapter.

All functions take *daily* strategy returns (simple returns, rf = 0).

Metrics
-------
  sharpe, sortino, calmar, max drawdown (+ duration), Ulcer index,
  CVaR / expected shortfall, Omega ratio, skew / kurtosis, hit rate,
  exposure (mean |position|), turnover, return per unit exposure.

Inference
---------
  sharpe_se_mertens     Mertens (2002) non-normal SE of the Sharpe ratio
  bootstrap_ci          stationary block bootstrap (Politis & Romano 1994)
  psr                   Probabilistic Sharpe Ratio (Bailey & López de Prado 2012)
  dsr                   Deflated Sharpe Ratio (Bailey & López de Prado 2014)
  sharpe_diff_test      Ledoit & Wolf (2008) HAC test for H0: SR_a = SR_b
  holm                  Holm (1979) step-down multiple-testing correction
  pbo_cscv              Probability of Backtest Overfitting, CSCV (Bailey et al. 2017)
  spa_test              Hansen (2005) Superior Predictive Ability test
  model_confidence_set  Hansen, Lunde & Nason (2011) MCS, T_max statistic
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

ANN = 252
EULER_GAMMA = 0.5772156649015329


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_runs(results_dir: str) -> Tuple[Dict[str, Dict[str, pd.DataFrame]], pd.DataFrame]:
    """
    Read results/<agent>/seed<k>/split<NN>.json.

    Returns
    -------
    daily : {agent: {"ret": DataFrame(date × seed), "pos": DataFrame(date × seed)}}
            the concatenated 2009-2024 out-of-sample track record per seed
    splits : long DataFrame, one row per (agent, seed, split) with its metrics
    """
    rets: Dict[str, Dict[int, List[pd.Series]]] = {}
    poss: Dict[str, Dict[int, List[pd.Series]]] = {}
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*", "seed*", "split*.json"))):
        with open(path) as f:
            rec = json.load(f)
        if rec.get("skipped"):
            continue
        agent, seed = rec["agent"], int(rec["seed"])
        idx = pd.to_datetime(rec["daily"]["date"])
        rets.setdefault(agent, {}).setdefault(seed, []).append(pd.Series(rec["daily"]["port_ret"], idx))
        poss.setdefault(agent, {}).setdefault(seed, []).append(pd.Series(rec["daily"]["position"], idx))
        row = {"agent": agent, "seed": seed, "split": rec["split"],
               "test_start": rec["test_start"], "test_end": rec["test_end"]}
        row.update(rec["metrics"])
        row.update({k: v for k, v in rec.get("diagnostics", {}).items() if np.isscalar(v)})
        rows.append(row)

    daily = {}
    for agent in rets:
        r = pd.DataFrame({s: pd.concat(v).sort_index() for s, v in rets[agent].items()})
        p = pd.DataFrame({s: pd.concat(v).sort_index() for s, v in poss[agent].items()})
        daily[agent] = {"ret": r.sort_index(axis=1), "pos": p.sort_index(axis=1)}
    return daily, pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Point metrics
# ─────────────────────────────────────────────────────────────────────────────

def sharpe(r) -> float:
    r = np.asarray(r, float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(ANN)) if sd > 0 else 0.0


def drawdown_series(r) -> np.ndarray:
    w = np.cumprod(1.0 + np.asarray(r, float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], w]))[1:]
    return w / peak - 1.0


def max_dd_duration(r) -> int:
    """Longest stretch (trading days) spent below a previous peak."""
    under = drawdown_series(r) < 0
    best = cur = 0
    for u in under:
        cur = cur + 1 if u else 0
        best = max(best, cur)
    return int(best)


def metrics(r, pos=None) -> Dict[str, float]:
    r = np.asarray(r, float)
    n = len(r)
    sd = r.std(ddof=1)
    dd = drawdown_series(r)
    neg = r[r < 0]
    q = np.quantile(r, 0.05)
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    ann_ret = r.mean() * ANN
    out = {
        "n_days": n,
        "sharpe": sharpe(r),
        "sharpe_se": sharpe_se_mertens(r) * np.sqrt(ANN),
        "psr_0": psr(r, 0.0),
        "ann_return": ann_ret,
        "ann_vol": sd * np.sqrt(ANN),
        "sortino": float(r.mean() / np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(ANN)) if len(neg) else 0.0,
        "max_drawdown": float(dd.min()),
        "max_dd_days": max_dd_duration(r),
        "calmar": float(ann_ret / abs(dd.min())) if dd.min() < 0 else np.nan,
        "ulcer_index": float(np.sqrt((dd ** 2).mean())),
        "cvar_95": float(r[r <= q].mean()),
        "omega_0": float(gains / losses) if losses > 0 else np.nan,
        "skew": float(stats.skew(r)),
        "excess_kurtosis": float(stats.kurtosis(r)),
        "hit_rate": float((r[r != 0] > 0).mean()) if (r != 0).any() else np.nan,
    }
    if pos is not None:
        p = np.asarray(pos, float)
        expo = np.abs(p).mean()
        out["exposure"] = float(expo)
        out["turnover_ann"] = float(np.abs(np.diff(np.concatenate([[0.0], p]))).mean() * ANN)
        out["return_per_exposure"] = float(ann_ret / expo) if expo > 1e-9 else np.nan
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Inference on the Sharpe ratio
# ─────────────────────────────────────────────────────────────────────────────

def sharpe_se_mertens(r) -> float:
    """Per-period SE of the (non-annualised) Sharpe ratio, Mertens (2002)."""
    r = np.asarray(r, float)
    sr = r.mean() / r.std(ddof=1)
    g3, g4 = stats.skew(r), stats.kurtosis(r, fisher=False)
    return float(np.sqrt((1 + 0.5 * sr ** 2 - g3 * sr + (g4 - 3) / 4 * sr ** 2) / len(r)))


def psr(r, sr_benchmark_ann: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio: P(true SR > benchmark), non-normal returns."""
    r = np.asarray(r, float)
    sr = r.mean() / r.std(ddof=1)
    sr_b = sr_benchmark_ann / np.sqrt(ANN)
    g3, g4 = stats.skew(r), stats.kurtosis(r, fisher=False)
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return float(stats.norm.cdf((sr - sr_b) * np.sqrt(len(r) - 1) / denom))


def dsr(r, n_trials: int, trial_sharpes_ann: Optional[Sequence[float]] = None,
        var_trial_sr_ann: Optional[float] = None) -> Tuple[float, float]:
    """
    Deflated Sharpe Ratio.  Corrects the PSR for selecting the best of
    ``n_trials`` configurations.  The expected maximum Sharpe under the null
    is built from the cross-trial variance of Sharpe ratios.

    Returns (dsr, sr0_ann) where sr0_ann is the deflated benchmark.
    """
    if var_trial_sr_ann is None:
        var_trial_sr_ann = float(np.var(trial_sharpes_ann, ddof=1))
    v = var_trial_sr_ann / ANN                     # per-period variance
    n = max(int(n_trials), 2)
    e_max = np.sqrt(v) * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n)
                          + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n * np.e)))
    sr0_ann = float(e_max * np.sqrt(ANN))
    return psr(r, sr0_ann), sr0_ann


def _stationary_indices(n: int, n_boot: int, block: float, rng) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices, shape (n_boot, n)."""
    p = 1.0 / block
    idx = np.empty((n_boot, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, n_boot)
    jump = rng.random((n_boot, n)) < p
    fresh = rng.integers(0, n, (n_boot, n))
    for t in range(1, n):
        idx[:, t] = np.where(jump[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def bootstrap_ci(r, stat=sharpe, n_boot: int = 2000, block: float = 21.0,
                 alpha: float = 0.05, seed: int = 0) -> Tuple[float, float]:
    r = np.asarray(r, float)
    idx = _stationary_indices(len(r), n_boot, block, np.random.default_rng(seed))
    samples = r[idx]
    if stat is sharpe:
        vals = samples.mean(1) / samples.std(1, ddof=1) * np.sqrt(ANN)
    else:
        vals = np.array([stat(s) for s in samples])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def sharpe_diff_test(ra, rb, lags: Optional[int] = None) -> Dict[str, float]:
    """
    Ledoit & Wolf (2008) test of H0: SR_a = SR_b on aligned daily returns,
    delta method with a Newey-West (Bartlett) HAC covariance.
    """
    ra, rb = np.asarray(ra, float), np.asarray(rb, float)
    n = len(ra)
    lags = lags if lags is not None else int(np.floor(4 * (n / 100) ** (2 / 9)))
    mu_a, mu_b = ra.mean(), rb.mean()
    g_a, g_b = (ra ** 2).mean(), (rb ** 2).mean()
    sd_a, sd_b = np.sqrt(g_a - mu_a ** 2), np.sqrt(g_b - mu_b ** 2)
    diff = mu_a / sd_a - mu_b / sd_b
    grad = np.array([g_a / sd_a ** 3, -g_b / sd_b ** 3,
                     -0.5 * mu_a / sd_a ** 3, 0.5 * mu_b / sd_b ** 3])
    y = np.column_stack([ra - mu_a, rb - mu_b, ra ** 2 - g_a, rb ** 2 - g_b])
    psi = y.T @ y / n
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        gam = y[l:].T @ y[:-l] / n
        psi += w * (gam + gam.T)
    se = float(np.sqrt(max(grad @ psi @ grad / n, 1e-18)))
    z = diff / se
    return {"diff_ann": float(diff * np.sqrt(ANN)), "se_ann": se * np.sqrt(ANN),
            "z": float(z), "p_value": float(2 * (1 - stats.norm.cdf(abs(z))))}


def holm(pvals: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(pvals), float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


# ─────────────────────────────────────────────────────────────────────────────
# Tables
# ─────────────────────────────────────────────────────────────────────────────

def summary_table(daily: Dict[str, Dict[str, pd.DataFrame]], agents: Sequence[str],
                  exclude: Optional[Sequence[Tuple[str, str]]] = None,
                  n_boot: int = 2000) -> pd.DataFrame:
    """
    One row per agent.  Point metrics use the seed-averaged daily return
    (the equal-weight ensemble of seeds); 'sharpe_seed_sd' reports the
    dispersion of the per-seed Sharpe ratios.
    exclude: list of (start, end) date ranges to drop (e.g. split 3).
    """
    rows = []
    for a in agents:
        ret, pos = daily[a]["ret"], daily[a]["pos"]
        if exclude:
            keep = np.ones(len(ret), bool)
            for s, e in exclude:
                keep &= ~((ret.index >= s) & (ret.index < e))
            ret, pos = ret[keep], pos[keep]
        r_mean = ret.mean(axis=1).values
        m = metrics(r_mean, pos.mean(axis=1).values)
        per_seed = [sharpe(ret[c].dropna()) for c in ret.columns]
        m["sharpe_seed_mean"] = float(np.mean(per_seed))
        m["sharpe_seed_sd"] = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else np.nan
        m["n_seeds"] = ret.shape[1]
        m["sharpe_ci_lo"], m["sharpe_ci_hi"] = bootstrap_ci(r_mean, n_boot=n_boot)
        rows.append(pd.Series(m, name=a))
    return pd.DataFrame(rows)


def pairwise_tests(daily, agents: Sequence[str]) -> pd.DataFrame:
    """All pairs; p-values Holm-adjusted across the family."""
    rows = []
    for i, a in enumerate(agents):
        for b in agents[i + 1:]:
            ra = daily[a]["ret"].mean(axis=1)
            rb = daily[b]["ret"].mean(axis=1)
            j = ra.index.intersection(rb.index)
            t = sharpe_diff_test(ra.loc[j].values, rb.loc[j].values)
            rows.append({"a": a, "b": b, **t})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm(df["p_value"])
    return df


def period_table(daily, agents: Sequence[str], periods: Dict[str, Tuple[str, str]]) -> pd.DataFrame:
    """Sharpe / return / max-DD inside named calendar windows (e.g. crises)."""
    rows = []
    for name, (s, e) in periods.items():
        for a in agents:
            r = daily[a]["ret"].mean(axis=1)
            r = r[(r.index >= s) & (r.index <= e)].values
            if len(r) < 10:
                continue
            rows.append({"period": name, "agent": a, "days": len(r),
                         "total_return": float(np.prod(1 + r) - 1),
                         "sharpe": sharpe(r), "max_drawdown": float(drawdown_series(r).min())})
    return pd.DataFrame(rows)


def conditional_table(daily, agents: Sequence[str], condition: pd.Series,
                      label: str = "bucket") -> pd.DataFrame:
    """Sharpe and mean |position| per bucket of a *causal* conditioning
    variable (e.g. realised-vol tercile known at the decision time)."""
    rows = []
    for a in agents:
        r = daily[a]["ret"].mean(axis=1)
        p = daily[a]["pos"].mean(axis=1)
        c = condition.reindex(r.index)
        for b in c.dropna().unique():
            m = (c == b).values
            rows.append({label: b, "agent": a, "days": int(m.sum()),
                         "sharpe": sharpe(r.values[m]),
                         "ann_return": float(r.values[m].mean() * ANN),
                         "exposure": float(np.abs(p.values[m]).mean())})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Data-snooping-robust inference across many strategies
# ─────────────────────────────────────────────────────────────────────────────

def vol_normalise(R: np.ndarray, target_ann: float = 0.10) -> np.ndarray:
    """Scale each column to the same (ex-post) volatility, so that a mean-return
    comparison is a Sharpe comparison.  Presentation/inference device only."""
    R = np.asarray(R, float)
    return R / R.std(axis=0, ddof=1) * (target_ann / np.sqrt(ANN))


def pbo_cscv(R: np.ndarray, n_blocks: int = 16) -> Dict[str, Any]:
    """
    Probability of Backtest Overfitting via Combinatorially Symmetric
    Cross-Validation (Bailey, Borwein, López de Prado & Zhu 2017).

    R: (T, N) daily returns of N candidate configurations on the same days.
    For every split of the S blocks into IS/OOS halves, the configuration with
    the best IS Sharpe is located in the OOS Sharpe ranking; its relative rank
    ω gives the logit λ = ln(ω / (1-ω)).  PBO = P(λ ≤ 0), i.e. the probability
    that the IS winner is below the OOS median.
    """
    from itertools import combinations
    R = np.asarray(R, float)
    T, N = R.shape
    L = T // n_blocks
    blocks = [np.arange(i * L, (i + 1) * L) for i in range(n_blocks)]
    lam, sr_is_best, sr_oos_best = [], [], []
    for c in combinations(range(n_blocks), n_blocks // 2):
        is_idx = np.concatenate([blocks[i] for i in c])
        oos_idx = np.concatenate([blocks[i] for i in range(n_blocks) if i not in c])
        a, b = R[is_idx], R[oos_idx]
        sr_is = a.mean(0) / a.std(0, ddof=1)
        sr_oos = b.mean(0) / b.std(0, ddof=1)
        k = int(np.argmax(sr_is))
        rank = stats.rankdata(sr_oos)[k]            # 1 = worst … N = best
        w = rank / (N + 1)
        lam.append(np.log(w / (1 - w)))
        sr_is_best.append(sr_is[k] * np.sqrt(ANN))
        sr_oos_best.append(sr_oos[k] * np.sqrt(ANN))
    lam = np.asarray(lam)
    slope = np.polyfit(sr_is_best, sr_oos_best, 1)[0]
    return {"pbo": float(np.mean(lam <= 0)), "n_combinations": len(lam), "n_configs": N,
            "logits": lam, "sr_is_best": np.asarray(sr_is_best),
            "sr_oos_best": np.asarray(sr_oos_best), "degradation_slope": float(slope),
            "p_oos_loss": float(np.mean(np.asarray(sr_oos_best) < 0))}


def spa_test(perf: np.ndarray, bench: np.ndarray, n_boot: int = 2000,
             block: float = 21.0, seed: int = 0) -> Dict[str, Any]:
    """
    Hansen (2005) Superior Predictive Ability test.
    H0: no model has higher expected performance than the benchmark.
    perf: (T, m) per-period performance of m models; bench: (T,).
    Returns consistent (c), lower (l) and upper (u = White's Reality Check)
    p-values.
    """
    d = np.asarray(perf, float) - np.asarray(bench, float)[:, None]
    n, m = d.shape
    dbar = d.mean(0)
    idx = _stationary_indices(n, n_boot, block, np.random.default_rng(seed))
    dstar = np.stack([d[i].mean(0) for i in idx])          # (B, m)
    omega = np.sqrt(n) * dstar.std(0, ddof=1)
    omega = np.where(omega > 0, omega, 1e-12)
    t_obs = max(float(np.max(np.sqrt(n) * dbar / omega)), 0.0)
    thr = -np.sqrt(omega ** 2 / n * 2 * np.log(np.log(n)))
    g = {"l": np.minimum(dbar, 0), "c": np.where(dbar >= thr, dbar, 0.0), "u": dbar}
    out = {"t_stat": t_obs, "t_individual": np.sqrt(n) * dbar / omega}
    for k, gk in g.items():
        z = dstar - gk                                     # recentred under H0
        tb = np.maximum(np.max(np.sqrt(n) * z / omega, axis=1), 0.0)
        out[f"p_{k}"] = float(np.mean(tb >= t_obs))
    return out


def model_confidence_set(loss: np.ndarray, names: Sequence[str], alpha: float = 0.10,
                         n_boot: int = 2000, block: float = 21.0,
                         seed: int = 0) -> pd.DataFrame:
    """
    Hansen, Lunde & Nason (2011) Model Confidence Set, T_max statistic.
    loss: (T, m) per-period losses (lower = better).  Returns one row per
    model with its MCS p-value and whether it is in the (1-alpha) set.
    """
    L = np.asarray(loss, float)
    n, m = L.shape
    idx = _stationary_indices(n, n_boot, block, np.random.default_rng(seed))
    Lbar = L.mean(0)
    Lstar = np.stack([L[i].mean(0) for i in idx])         # (B, m)
    alive = list(range(m))
    pvals, order, running = {}, [], 0.0
    while len(alive) > 1:
        a = np.array(alive)
        di = Lbar[a] - Lbar[a].mean()                      # d_i. (relative loss)
        dstar = Lstar[:, a] - Lstar[:, a].mean(1, keepdims=True)
        var = ((dstar - di) ** 2).mean(0)
        t = di / np.sqrt(np.maximum(var, 1e-18))
        tmax_b = ((dstar - di) / np.sqrt(np.maximum(var, 1e-18))).max(1)
        p = float(np.mean(tmax_b >= t.max()))
        running = max(running, p)
        worst = int(a[np.argmax(t)])
        pvals[worst] = running
        order.append(worst)
        alive.remove(worst)
    pvals[alive[0]] = 1.0
    df = pd.DataFrame({"model": list(names), "mean_loss": Lbar,
                       "mcs_p": [pvals[i] for i in range(m)]})
    df["in_mcs"] = df.mcs_p >= alpha
    return df.sort_values("mcs_p", ascending=False).reset_index(drop=True)
