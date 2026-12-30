"""
Planet curve -> gap -> z-score -> Gate A primary metric.

For every weekly observation date t (stocks of the week just released):
  1. planets = the 24 ABC draws calibrated on physical data up to Dec 31 of the
     previous year (walk-forward refit each January);
  2. state: observed s_t, week of year, and the shock x_t inferred by inverting
     the planner's policy on the last 4 weekly stock changes (mean of the four
     single-week inversions, which damps the measurement noise);
  3. planet forward price of each delivery month = mean simulated price over the
     weeks of that month (common random numbers across planets);
  4. tracked calendar spreads of the SAME contracts: ln(F(m2)/F(m3)), ln(F(m3)/F(m4)).

Market prices enter only in `market_panel` (evaluation; PRICE_LEDGER.md).
"""
from __future__ import annotations

import io
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd

from src.planet import model as M
from src.planet.data import PlanetData

SPREADS = {"2_3": (2, 3), "3_4": (3, 4)}


def load_planets(root: str, year_until: int) -> List[M.Theta]:
    path = os.path.join(root, "results", "planet", "planets", f"planets_until_{year_until}.json")
    with open(path) as f:
        res = json.load(f)
    return [M.Theta.from_dict(r["theta"]) for r in res["kept"]]


def _curve_year(args) -> pd.DataFrame:
    root, year, cfg, dates, phys_json = args
    phys = pd.read_json(io.StringIO(phys_json), orient="split")
    planets = load_planets(root, year - 1)
    g = cfg["model"]["grid"]
    sols = [M.solve(th, g["n_s"], g["n_a"], g["n_x"], g["max_cycles"], g["tol"]) for th in planets]
    cc = cfg["curve"]
    rows = []
    for t in dates:
        i = phys.index.get_loc(t)
        if i < 5:
            continue
        hist = phys.iloc[i - 4:i + 1]
        s_now, w_now, week_end = float(hist["s"].iloc[-1]), int(hist["woy"].iloc[-1]), hist["week_end"].iloc[-1]
        months = [pd.Period(m, "M") for m in phys.loc[t, ["m1", "m2", "m3", "m4"]]]
        seed = int(pd.Timestamp(t).strftime("%Y%m%d"))
        per_planet = []
        for sol in sols:
            xs = [M.infer_x(sol, int(hist["woy"].iloc[k]), float(hist["s"].iloc[k - 1]), float(hist["s"].iloc[k]))
                  for k in range(1, 5)]
            x_hat = float(np.mean(xs))
            # 4 batches of paths for the Monte-Carlo s.e.
            batches = [M.forward_prices(sol, s_now, x_hat, w_now, pd.Timestamp(week_end), months,
                                        cc["n_paths"] // 4, cc["horizon_weeks"], seed + b) for b in range(4)]
            F = np.mean(batches, axis=0)
            sp = {k: np.log(F[a - 1] / F[b - 1]) for k, (a, b) in SPREADS.items()}
            sp_b = {k: np.std([np.log(Fb[a - 1] / Fb[b - 1]) for Fb in batches], ddof=1) / 2
                    for k, (a, b) in SPREADS.items()}
            per_planet.append({**{f"model_{k}": v for k, v in sp.items()},
                               **{f"mcse_{k}": v for k, v in sp_b.items()}, "x_hat": x_hat})
        pp = pd.DataFrame(per_planet)
        row = {"date": t, "s": s_now, "woy": w_now, "x_hat": pp["x_hat"].mean()}
        for k in SPREADS:
            row[f"model_{k}"] = pp[f"model_{k}"].mean()
            row[f"var_planets_{k}"] = pp[f"model_{k}"].var(ddof=1)
            row[f"mcse_{k}"] = float(np.sqrt((pp[f"mcse_{k}"] ** 2).mean() / len(pp)))
            row[f"agree_{k}"] = np.nan          # filled once the gap sign is known
            row[f"_planets_{k}"] = pp[f"model_{k}"].tolist()
        rows.append(row)
    return pd.DataFrame(rows)


def planet_curves(root: str, start: str, end: str, workers: int = 14) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    D = PlanetData(root)
    cfg = D.cfg
    phys = D.physical(end)
    mk = D.market_curve(phys.index)
    phys = phys.join(mk[["m1", "m2", "m3", "m4"]].astype(str))
    sel = phys.loc[start:end].index
    jobs = []
    for y in sorted(set(sel.year)):
        d = sel[sel.year == y]
        jobs.append((root, y, cfg, list(d), phys.loc[:d.max()].to_json(orient="split", date_format="iso")))
    with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
        parts = list(ex.map(_curve_year, jobs))
    out = pd.concat(parts).set_index("date").sort_index()
    out.index = pd.to_datetime(out.index)
    return out


def market_panel(root: str, dates: pd.DatetimeIndex, horizon: int = 4) -> pd.DataFrame:
    """Market tracked spreads at t and their change over the next ``horizon`` weekly
    observations, for the same contracts.  Evaluation only (prices)."""
    from src.data import load_eia_curve
    D = PlanetData(root)
    dates = pd.DatetimeIndex(dates)
    allw = D.physical(dates.max()).index
    mk = D.market_curve(allw)
    F = mk[["F1", "F2", "F3", "F4"]].where(mk[["F1", "F2", "F3", "F4"]] > 0)
    f1m = mk["m1"]

    def price_of(date, month):
        k = (month - f1m.loc[date]).n + 1
        return F.loc[date, f"F{k}"] if 1 <= k <= 4 else np.nan

    rows = []
    pos = {d: i for i, d in enumerate(allw)}
    for t in dates:
        i = pos[t]
        t4 = allw[i + horizon] if i + horizon < len(allw) else None
        row = {"date": t}
        for k, (a, b) in SPREADS.items():
            ma, mb = mk.loc[t, f"m{a}"], mk.loc[t, f"m{b}"]
            now = np.log(price_of(t, ma) / price_of(t, mb))
            later = np.log(price_of(t4, ma) / price_of(t4, mb)) if t4 is not None and t4 <= D.holdout_start - pd.Timedelta(days=1) else np.nan
            row[f"mkt_{k}"] = now
            row[f"dmkt_{k}"] = later - now
        rows.append(row)
    out = pd.DataFrame(rows).set_index("date")
    # controls B2-B4 (B1 = stock deviation is added by the caller)
    real = load_eia_curve(root).dropna()
    f1 = real["F1"].where(real["F1"] > 0)
    out["carry_12"] = np.log(F["F1"] / F["F2"]).reindex(out.index)
    lf = np.log(f1).reindex(allw, method="ffill")
    out["trend_12m"] = (lf - lf.shift(52)).reindex(out.index)
    for k in SPREADS:
        hist = pd.Series([np.log(F.loc[d, f"F{SPREADS[k][0]}"] / F.loc[d, f"F{SPREADS[k][1]}"]) for d in allw], index=allw)
        out[f"spread_mr_{k}"] = (hist - hist.rolling(52, min_periods=26).mean()).reindex(out.index)
    return out


def add_gap(curves: pd.DataFrame, mkt: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    """Gap, premium (0.5 x expanding mean of past gaps), residual variance
    (trailing 104 weeks, past only) and z-score, per spread."""
    sc = cfg["signal"]
    df = curves.join(mkt, how="inner")
    for k in SPREADS:
        gap = df[f"mkt_{k}"] - df[f"model_{k}"]
        prem = 0.5 * gap.expanding(min_periods=26).mean().shift(1)
        resid = gap - prem
        rv = resid.rolling(sc["residual_var_weeks"], min_periods=52).var().shift(1)
        df[f"gap_{k}"] = gap
        df[f"premium_{k}"] = prem
        df[f"z_{k}"] = resid / np.sqrt(df[f"var_planets_{k}"] + df[f"mcse_{k}"] ** 2 + rv)
        sign = np.sign(resid)
        df[f"agree_{k}"] = [np.mean(np.sign(df.loc[d, f"mkt_{k}"] - np.array(p) - df.loc[d, f"premium_{k}"]) == s)
                            if np.isfinite(s) else np.nan for d, p, s in zip(df.index, df[f"_planets_{k}"], sign)]
    return df
