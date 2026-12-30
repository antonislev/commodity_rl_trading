"""
Dataset loading with documented data-integrity fixes.

Fix: 2020-04-20 (WTI May-2020 contract expiry, negative settle)
-----------------------------------------------------------------
Yahoo's continuous CL=F series settles at -37.63 on 2020-04-20.  The log
return is undefined for that day and the next, and the feature pipeline
forward-filled the previous day's return (-8.4 %) into both rows,
fabricating P&L.  Rule applied here: a day whose close is <= 0 earns 0, and
the move across it is booked on the next positive settle, i.e.
r(2020-04-21) = log(10.01 / 18.27) = -60 %.  Simply zeroing both days would
delete the crash but keep the rebound that follows, biasing long positions
upward.  Days with a non-positive close are listed in
``df.attrs['excluded_days']``.

Also applied: exchange holidays that were forward-filled into the series
are dropped (``drop_holiday_rows``), and the momentum columns used by the
rule baselines are recomputed from the investable returns
(``recompute_momentum``).

Fix: roll gaps (CL=F is the *unadjusted* front contract)
-------------------------------------------------------
On the first trading day after each CL expiry the continuous series jumps
from the expiring contract to the next one.  That price gap is not earned by
any futures position (in contango, 73 % of 2009-2024 rolls, it is a fictitious
gain for longs; Standard PPO learned to be long on roll days to collect it).
``roll_adjust_returns`` replaces the roll-day return with the investable one,
F1_t / F2_{t-1} - 1, from EIA NYMEX settles (data/raw/eia), so
``log_return`` - used for P&L, rewards and forecasting targets - is the
return of a position rolled at expiry.  ``is_roll`` marks the roll days and
the environment charges the roll cost on exactly those days.  The EIA series
ends 2024-04-05, so the dataset is truncated there.  Price-level features
(SMA ratios, ROC, RSI, ...) are left on the observed CL=F prices - that is
what a trader sees.

Real term-structure features (``add_curve_features``)
-----------------------------------------------------
The original 'curve' columns were momentum-based proxies (correlation with
the real F1/F2 carry: 0.11).  They are replaced in the feature list by
carry_1_2 = 12·ln(F1/F2), slope_1_4 = 4·ln(F1/F4) and carry_chg_21d; the
regime_curve and roll_period features are rebuilt from the real curve and
the real expiry calendar.  The proxy columns stay in the frame, unused.
"""

from __future__ import annotations

import json
import os
from typing import List, Tuple

import numpy as np
import pandas as pd


CURVE_FEATURE_MAP = {"curve_slope_1_3m": "carry_1_2",
                     "curve_slope_3_12m": "slope_1_4",
                     "carry_signal_21d": "carry_chg_21d"}


def load_dataset(
    project_root: str,
    commodity: str = "WTI_Crude_Oil",
    roll_adjust: bool = True,
) -> Tuple[pd.DataFrame, List[str], List[dict]]:
    """Return (df, feature_list, splits) with data fixes applied.
    ``roll_adjust=False`` reproduces the pre-fix dataset (archive/results/prefix_roll)."""
    feat_dir = os.path.join(project_root, "data", "features")
    df = pd.read_parquet(os.path.join(feat_dir, f"{commodity}_features.parquet"))
    with open(os.path.join(feat_dir, "feature_config.json")) as f:
        features = json.load(f)["all_features"]
    with open(os.path.join(feat_dir, "walkforward_splits.json")) as f:
        splits = [{k: pd.Timestamp(v) for k, v in s.items()
                   if k in ("train_start", "train_end", "test_start", "test_end")}
                  for s in json.load(f)]
    df = fix_nonpositive_prices(df)
    df = scheduled_calendar_features(df)
    df = drop_holiday_rows(df)
    if roll_adjust:
        curve = load_eia_curve(project_root)
        df = df.loc[df.index <= curve.index.max()].copy()
        df = roll_adjust_returns(df, curve)
        df = add_curve_features(df, curve)
        features = [CURVE_FEATURE_MAP.get(f, f) for f in features]
    df = recompute_momentum(df, from_returns=roll_adjust)
    return df, features, splits


# ─────────────────────────────────────────────────────────────────────────────
# Futures curve (EIA NYMEX WTI contracts 1-4) and roll adjustment
# ─────────────────────────────────────────────────────────────────────────────

def load_eia_curve(project_root: str) -> pd.DataFrame:
    """Daily settles of NYMEX WTI contracts 1-4 (EIA series RCLC1-4)."""
    eia = os.path.join(project_root, "data", "raw", "eia")
    out = {}
    for k in (1, 2, 3, 4):
        d = pd.read_excel(os.path.join(eia, f"RCLC{k}d.xls"), sheet_name="Data 1", skiprows=2)
        out[f"F{k}"] = d.set_index(d.columns[0]).iloc[:, 0].astype(float)
    f = pd.DataFrame(out)
    f.index = pd.to_datetime(f.index)
    return f.sort_index()


def cl_roll_days(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """First trading day after each CL expiry.  NYMEX rule: trading ends 3
    business days before the 25th calendar day of the month preceding
    delivery (if the 25th is not a business day, 3 business days before the
    last business day preceding the 25th).  ``days`` is the trading calendar.
    The calendar is fixed in advance, so it is causal information."""
    days = pd.DatetimeIndex(days)
    out = []
    for (y, m), _ in pd.Series(1, index=days).groupby([days.year, days.month]):
        d25 = pd.Timestamp(y, m, 25)
        prior = days[days < d25]
        if len(prior) == 0:
            continue
        base = d25 if d25 in days else prior[-1]
        before = days[days < base]
        if len(before) < 3:
            continue
        nxt = days[days > before[-3]]
        if len(nxt):
            out.append(nxt[0])
    return pd.DatetimeIndex(out)


def roll_adjust_returns(df: pd.DataFrame, curve: pd.DataFrame) -> pd.DataFrame:
    """Replace the roll-day return by the investable one (see module doc)."""
    df = df.copy()
    rd = cl_roll_days(df.index)
    is_roll = df.index.isin(rd)
    f = curve.reindex(df.index)
    f1, f1p, f2p = f["F1"], f["F1"].shift(1), f["F2"].shift(1)
    gap = (f1 / f1p - f1 / f2p).where(is_roll & (f1p > 0) & (f2p > 0) & (f1 > 0))
    missing = int((is_roll & gap.isna()).sum())
    gap = gap.fillna(0.0)
    simple = np.expm1(df["log_return"]) - gap
    df["log_return"] = np.log1p(simple)
    if "simple_return" in df.columns:
        df["simple_return"] = simple
    df["is_roll"] = is_roll.astype(float)
    df.attrs["roll_days"] = int(is_roll.sum())
    df.attrs["roll_days_without_curve"] = missing
    df.attrs["roll_gap_total"] = float(gap.sum())
    return df


def add_curve_features(df: pd.DataFrame, curve: pd.DataFrame) -> pd.DataFrame:
    """Real term-structure features, all known at the close of day t."""
    f = curve.where(curve > 0).reindex(df.index).ffill(limit=3)
    df["carry_1_2"] = 12.0 * np.log(f["F1"] / f["F2"])          # >0 = backwardation
    df["slope_1_4"] = 4.0 * np.log(f["F1"] / f["F4"])
    df["carry_chg_21d"] = df["carry_1_2"].diff(21)
    m = df["carry_1_2"].rolling(252, min_periods=63).mean()
    sd = df["carry_1_2"].rolling(252, min_periods=63).std()
    df["regime_curve"] = ((df["carry_1_2"] - m) / sd).clip(-5, 5)
    # 1 in the five trading days up to and including the roll day.
    is_roll = df["is_roll"].values.astype(bool)
    near = np.zeros(len(df))
    for i in np.flatnonzero(is_roll):
        near[max(0, i - 4): i + 1] = 1.0
    df["roll_period"] = near
    for c in ("carry_1_2", "slope_1_4", "carry_chg_21d", "regime_curve"):
        df[c] = df[c].bfill().fillna(0.0)    # only the first rows of 2005-06 lack history
    return df


def _days_to_next(index: pd.DatetimeIndex, events: pd.DatetimeIndex, cap: int = 30) -> np.ndarray:
    ev = np.sort(events.values)
    pos = np.searchsorted(ev, index.values, side="left")        # first event >= date
    out = np.full(len(index), float(cap))
    ok = pos < len(ev)
    days = (ev[pos[ok]] - index.values[ok]) / np.timedelta64(1, "D")
    out[ok] = np.minimum(days, cap)
    return out


def scheduled_calendar_features(df: pd.DataFrame, events=None) -> pd.DataFrame:
    """Rebuild the OPEC / FOMC calendar features (same formulas as notebook 02)
    from meetings that were announced in advance; see src/calendar_events.py.
    ``events=(opec, fomc)`` overrides the calendars (used by the tests)."""
    from src.calendar_events import OPEC_SCHEDULED, FOMC_SCHEDULED
    opec, fomc = events if events is not None else (OPEC_SCHEDULED, FOMC_SCHEDULED)
    d_opec = _days_to_next(df.index, opec)
    d_fomc = _days_to_next(df.index, fomc)
    df["days_to_opec_norm"] = d_opec / 30.0
    df["days_to_fomc_norm"] = d_fomc / 30.0
    df["opec_meeting_week"] = (d_opec <= 7).astype(float)
    df["fomc_meeting_week"] = (d_fomc <= 7).astype(float)
    expiry = np.clip(22 - np.asarray(df.index.day), 0, 22) / 22.0
    df["event_pressure"] = ((1 - df["days_to_eia_norm"]) * 0.40
                            + (1 - df["days_to_opec_norm"]) * 0.35
                            + (1 - df["days_to_fomc_norm"]) * 0.15
                            + (1 - expiry) * 0.10).clip(0, 1)
    return df


def drop_holiday_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exchange holidays that the raw pipeline inserted as business days
    with a forward-filled close (volume 0, return 0, close unchanged; ~9 per
    year: New Year, MLK, Presidents, Good Friday, Memorial, July 4, Labor,
    Thanksgiving, Christmas).  They are not trading days: keeping them adds
    fake zero-return days (biasing vol and Sharpe), lets agents trade and pay
    costs on closed days, and puts ~261 rows in a 252-day year.  The return of
    the next real day already spans the holiday, so no P&L is lost."""
    fake = (df["volume"] == 0) & (df["log_return"] == 0) & (df["close"] == df["close"].shift(1))
    out = df.loc[~fake].copy()
    out.attrs = dict(df.attrs)
    out.attrs["dropped_holidays"] = int(fake.sum())
    return out


def recompute_momentum(df: pd.DataFrame, from_returns: bool = False) -> pd.DataFrame:
    """momentum_{1,3,6,12}m (used only by the rule baselines) on real trading
    days.  The stored values were divided by the negative 2020-04-20 settle for
    a month (e.g. 2020-05-19: -186 %).  from_returns=True: cumulative investable
    (roll-adjusted) return, as in Moskowitz-Ooi-Pedersen; otherwise from the
    last positive close."""
    pc = df["close"].where(df["close"] > 0).ffill()
    cum = df["log_return"].fillna(0).cumsum()
    for col, n in (("momentum_1m", 21), ("momentum_3m", 63),
                   ("momentum_6m", 126), ("momentum_12m", 252)):
        if col in df.columns:
            df[col] = np.expm1(cum - cum.shift(n)) if from_returns else pc / pc.shift(n) - 1.0
    return df


def fix_nonpositive_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Zero the return on days with close <= 0 and book the move across them
    on the next positive settle (log of close / last positive close)."""
    df = df.copy()
    close = df["close"]
    nonpos = close <= 0
    if not nonpos.any():
        df.attrs["excluded_days"] = []
        return df
    last_pos = close.where(~nonpos).ffill().shift(1)          # last positive close before t
    after = (~nonpos) & nonpos.shift(1, fill_value=False)     # first positive day after a run
    df.loc[nonpos, "log_return"] = 0.0
    df.loc[after, "log_return"] = np.log(close[after] / last_pos[after])
    if "simple_return" in df.columns:
        df.loc[nonpos, "simple_return"] = 0.0
        df.loc[after, "simple_return"] = close[after] / last_pos[after] - 1.0
    df.attrs["excluded_days"] = [str(d.date()) for d in df.index[nonpos]]
    return df
