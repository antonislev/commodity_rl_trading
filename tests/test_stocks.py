"""Point-in-time checks for the EIA weekly stock features (src/stocks.py)."""
import os

import numpy as np
import pandas as pd

from src.stocks import RELEASE_LAG_DAYS, load_weekly, seasonal_deviation, stock_features, to_daily

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_weekly_values_appear_only_after_release():
    w = load_weekly(ROOT)["us_stocks"].loc["2015":"2016"]
    days = pd.bdate_range("2015-01-01", "2016-12-31")
    d = to_daily(w.to_frame(), days)["us_stocks"]
    for (prev_end, prev_val), (week_end, val) in zip(w.iloc[:-1].items(), w.iloc[1:].items()):
        release = week_end + pd.Timedelta(days=RELEASE_LAG_DAYS)
        before = days[days < release]
        on = days[days >= release]
        assert d.loc[before[-1]] == prev_val          # still last week's figure
        if len(on):
            assert d.loc[on[0]] == val                # new figure from release day


def test_seasonal_deviation_uses_only_past():
    s = load_weekly(ROOT)["us_stocks"].rename("us").dropna()
    full = seasonal_deviation(s)
    cut = seasonal_deviation(s.loc[:"2012-06-30"])
    common = cut.dropna().index
    assert np.allclose(full.loc[common], cut.loc[common])


def test_stock_features_unchanged_by_future_data():
    days = pd.bdate_range("2005-01-01", "2020-12-31")
    a = stock_features(ROOT, days).loc[:"2012-12-31"]
    b = stock_features(ROOT, days[days <= "2012-12-31"])
    pd.testing.assert_frame_equal(a, b)
