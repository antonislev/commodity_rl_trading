"""
Dataset loading with documented data-integrity fixes.

Fix: 2020-04-20 / 2020-04-21 (WTI May-2020 contract expiry, negative settle)
------------------------------------------------------------------------------
Yahoo's continuous CL=F series settles at -37.63 on 2020-04-20.  The log
return is undefined for that day and for the day after, and the feature
pipeline forward-filled the previous day's return (-8.4 %) into both rows,
fabricating P&L.  A real front-month position would have been rolled before
expiry, but the series does not contain the next contract, so the correct
return cannot be reconstructed.  We mark both days as untradeable
(log_return = 0) and record them in ``df.attrs['excluded_days']``.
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
    """Zero the return on any day whose close, or previous close, is <= 0."""
    df = df.copy()
    close = df["close"]
    bad = (close <= 0) | (close.shift(1) <= 0)
    df.loc[bad, "log_return"] = 0.0
    if "simple_return" in df.columns:
        df.loc[bad, "simple_return"] = 0.0
    df.attrs["excluded_days"] = [str(d.date()) for d in df.index[bad]]
    return df
