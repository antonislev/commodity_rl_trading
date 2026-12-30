"""
Planet-agent data layer: weekly physical state and the market curve, with the
holdout locked.

Everything is on the weekly release calendar: the week ending Friday ``f`` is
known at the close of Thursday ``f + 6 days`` (src.stocks.RELEASE_LAG_DAYS); the
decision/observation date of that week is the first trading day on or after it.

Units (configs/planet.yaml):
  D_t     trailing 52-week mean of refinery crude input x 7   (kbbl / week)
  s_w     stocks / D_t                                        (weeks of demand)
  L_t     trailing 5-year mean of s_w                         (normal level)
  s       s_w / L_t        the planet's state, 1 = normal level
  ds      Δstocks / (D_t L_t)   weekly stock change in the same units
  d       1 / L_t          one week of demand in the same units

The market curve (EIA F1..F4) is used only by the signal/evaluation modules and
is logged in planet/PRICE_LEDGER.md.  Any request that reaches the holdout
raises ``HoldoutLocked`` unless the environment variable PLANET_UNLOCK_HOLDOUT
equals the token written in the frozen manifest (WP10).
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
import yaml

from src.data import cl_roll_days, load_eia_curve
from src.stocks import RELEASE_LAG_DAYS, load_weekly


class HoldoutLocked(RuntimeError):
    pass


def load_planet_config(root: str) -> dict:
    with open(os.path.join(root, "configs", "planet.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def _unlocked(root: str) -> bool:
    tok = os.environ.get("PLANET_UNLOCK_HOLDOUT")
    path = os.path.join(root, "planet", "FROZEN_MANIFEST.yaml")
    if not tok or not os.path.exists(path):
        return False
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f).get("unlock_token") == tok


class PlanetData:
    def __init__(self, root: str):
        self.root = root
        self.cfg = load_planet_config(root)
        self.holdout_start = pd.Timestamp(self.cfg["periods"]["holdout"][0])
        self.end = pd.Timestamp(self.cfg["periods"]["holdout"][1])

    # ── lock ────────────────────────────────────────────────────────────────
    def _check(self, until: pd.Timestamp) -> None:
        if pd.Timestamp(until) >= self.holdout_start and not _unlocked(self.root):
            raise HoldoutLocked(f"data on/after {self.holdout_start.date()} are locked until WP11")

    # ── physical state (no prices) ─────────────────────────────────────────
    def physical(self, until: Optional[str] = None) -> pd.DataFrame:
        """Weekly physical panel indexed by the observation (release) date."""
        until = pd.Timestamp(until) if until is not None else self.holdout_start - pd.Timedelta(days=1)
        self._check(until)
        u = self.cfg["units"]
        w = load_weekly(self.root)
        w = w[w.index >= "1982-01-01"]
        D = (w["refinery_input"] * 7).rolling(u["demand_window_weeks"], min_periods=26).mean()
        s_w = w["us_stocks"] / D
        L = s_w.rolling(52 * u["normal_level_years"], min_periods=52 * 3).mean()
        out = pd.DataFrame({
            "week_end": w.index,
            "stocks": w["us_stocks"], "D": D, "L": L,
            "s": s_w / L,
            "ds": w["us_stocks"].diff() / (D * L),
            "d": 1.0 / L,
            "woy": np.minimum(w.index.isocalendar().week.values.astype(int), 52) - 1,   # 0..51
        })
        out.index = self._obs_dates(w.index)
        out.index.name = "date"
        out = out[~out.index.duplicated(keep="last")]
        return out.loc[:until].dropna(subset=["s"])

    # ── market curve (prices: evaluation only, see PRICE_LEDGER.md) ─────────
    def market_curve(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        """F1..F4 settles on ``dates`` plus the delivery month of each contract."""
        dates = pd.DatetimeIndex(dates)
        if len(dates):
            self._check(dates.max())
        f = load_eia_curve(self.root).dropna()
        f = f.reindex(dates, method="ffill", tolerance=pd.Timedelta(days=4))
        f1_month = front_delivery_month(dates, load_eia_curve(self.root).dropna().index)
        for k in range(4):
            f[f"m{k+1}"] = [m + k for m in f1_month]
        return f

    @staticmethod
    def _obs_dates(week_end: pd.DatetimeIndex) -> pd.DatetimeIndex:
        rel = pd.DatetimeIndex(week_end) + pd.Timedelta(days=RELEASE_LAG_DAYS)
        return pd.DatetimeIndex([d if d.weekday() < 5 else d + pd.offsets.BDay(1) for d in rel])


def front_delivery_month(dates: pd.DatetimeIndex, trading_days: pd.DatetimeIndex) -> list:
    """Delivery month (pd.Period, monthly) of the front contract on each date.
    In calendar month M the front contract delivers M+1 until it expires, after
    which (from the roll day on) it delivers M+2."""
    rolls = pd.DatetimeIndex(cl_roll_days(trading_days))
    roll_of = {(d.year, d.month): d for d in rolls}
    out = []
    for d in pd.DatetimeIndex(dates):
        p = pd.Period(d, "M")
        r = roll_of.get((d.year, d.month))
        out.append(p + (2 if (r is not None and d >= r) else 1))
    return out
