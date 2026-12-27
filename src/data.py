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
rule baselines are recomputed from positive closes (``recompute_momentum``).
"""

from __future__ import annotations

import json
import os
from typing import List, Tuple

import numpy as np
import pandas as pd


def load_dataset(
    project_root: str,
    commodity: str = "WTI_Crude_Oil",
) -> Tuple[pd.DataFrame, List[str], List[dict]]:
    """Return (df, feature_list, splits) with data fixes applied."""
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
    df = recompute_momentum(df)
    return df, features, splits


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


def recompute_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """momentum_{1,3,6,12}m (used only by the rule baselines) on real trading
    days, from the last positive close: the stored values divided by the
    negative 2020-04-20 settle for a month (e.g. 2020-05-19: -186 %)."""
    pc = df["close"].where(df["close"] > 0).ffill()
    for col, n in (("momentum_1m", 21), ("momentum_3m", 63),
                   ("momentum_6m", 126), ("momentum_12m", 252)):
        if col in df.columns:
            df[col] = pc / pc.shift(n) - 1.0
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
