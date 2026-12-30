"""
EIA weekly petroleum data (Weekly Petroleum Status Report), point-in-time.

Each weekly value refers to the week ending Friday and is published the
following Wednesday at 10:30 ET (Thursday after a Monday holiday).  We treat it
as known at the close of the **Thursday** after the week ends (Friday + 6 days),
which covers holiday delays; the NYMEX settle is at 14:30 ET, after release.

The history files hold the weekly estimates.  EIA does not overwrite them with
the later monthly (PSM) figures, so revisions are small; we have no first-print
archive, so this is noted as a limitation rather than modelled.

Files: data/raw/eia/<series>w.xls, downloaded from
https://www.eia.gov/dnav/pet/hist_xls/<series>w.xls
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

SERIES = {
    "us_stocks":      "WCESTUS1",               # US crude ending stocks excl. SPR, kbbl
    "cushing_stocks": "W_EPC0_SAX_YCUOK_MBBL",  # Cushing, OK ending stocks, kbbl
    "production":     "WCRFPUS2",               # US field production, kb/d
    "imports":        "WCRIMUS2",               # crude imports, kb/d
    "exports":        "WCREXUS2",               # crude exports, kb/d
    "refinery_input": "WCRRIUS2",               # refiner net input of crude, kb/d
    "refinery_util":  "WPULEUS3",               # % of operable capacity
}
RELEASE_LAG_DAYS = 6                            # Friday week end -> Thursday close


def load_weekly(project_root: str) -> pd.DataFrame:
    """Weekly frame indexed by week-ending date (Friday), one column per series."""
    eia = os.path.join(project_root, "data", "raw", "eia")
    out = {}
    for name, code in SERIES.items():
        d = pd.read_excel(os.path.join(eia, f"{code}w.xls"), sheet_name="Data 1", skiprows=2)
        s = d.set_index(d.columns[0]).iloc[:, 0].astype(float)
        s.index = pd.to_datetime(s.index)
        out[name] = s
    return pd.DataFrame(out).sort_index()


def seasonal_deviation(s: pd.Series, years: int = 5, min_years: int = 3) -> pd.Series:
    """
    log(s_t) minus the mean log level of the same calendar week in the previous
    ``years`` years (the industry's '5-year average').  Uses only past weeks.
    """
    s = s.dropna()
    ls = np.log(s)
    ref = []
    for k in range(1, years + 1):
        lag = ls.copy()
        lag.index = lag.index + pd.Timedelta(weeks=52 * k)          # same week, k years later
        ref.append(lag.reindex(ls.index, method="nearest", tolerance=pd.Timedelta(days=4)))
    ref = pd.concat(ref, axis=1)
    mean = ref.mean(axis=1).where(ref.notna().sum(axis=1) >= min_years)
    return (ls - mean).rename(f"{s.name}_dev")


def to_daily(weekly: pd.DataFrame, days: pd.DatetimeIndex,
             lag_days: int = RELEASE_LAG_DAYS) -> pd.DataFrame:
    """Forward-fill weekly values onto a trading calendar from their release date on."""
    w = weekly.copy()
    w.index = w.index + pd.Timedelta(days=lag_days)
    return w.reindex(w.index.union(days)).ffill().reindex(days)


def stock_features(project_root: str, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily, causal stock features on ``days``: US and Cushing seasonal deviation,
    plus the 4-week change of US stocks (log)."""
    w = load_weekly(project_root)
    feats = pd.DataFrame({
        "us_dev": seasonal_deviation(w["us_stocks"].rename("us")),
        "cushing_dev": seasonal_deviation(w["cushing_stocks"].rename("cushing")),
        "us_chg_4w": np.log(w["us_stocks"]).diff(4),
        "us_stocks": w["us_stocks"],
        "cushing_stocks": w["cushing_stocks"],
    })
    return to_daily(feats, days)
