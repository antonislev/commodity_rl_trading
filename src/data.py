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
    return fix_nonpositive_prices(df), features, splits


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
