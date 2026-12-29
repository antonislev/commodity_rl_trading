"""
Roll-gap re-accounting of every track record in results/final.

The market series (Yahoo CL=F) is the *unadjusted* front contract: on each
roll it jumps from the expiring contract to the next one, a price gap that no
futures holder earns (with contango, ~73 % of 2009-2024 rolls, it is a
fictitious gain for longs).  Using EIA NYMEX contracts 1-2 and the CL expiry
rule (trading ends 3 business days before the 25th of the month preceding
delivery, or before the last business day before the 25th), the investable
roll-day return is F1_t / F2_{t-1} - 1 instead of F1_t / F1_{t-1} - 1.

Positions are left unchanged (the policies saw the same inputs); only the P&L
on the ~12 roll days a year is restated:
    port_adj_t = port_ret_t - position_t × (R_unadj_t - R_adj_t)
Evaluation window: 2009-01-03 → 2024-04-05 (the EIA series ends there).
Caveat: the RL agents were *trained* on rewards that include the roll gaps.

    python experiments/roll_adjustment.py
writes results/final/tables/roll_adjusted.csv
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import analysis as A                           # noqa: E402
from src.data import load_dataset                       # noqa: E402

EIA = os.path.join(ROOT, "data", "raw", "eia")
END = "2024-04-05"


def load_eia() -> pd.DataFrame:
    out = {}
    for k in (1, 2):
        d = pd.read_excel(os.path.join(EIA, f"RCLC{k}d.xls"), sheet_name="Data 1", skiprows=2)
        out[f"F{k}"] = d.set_index(d.columns[0]).iloc[:, 0]
    f = pd.DataFrame(out)
    f.index = pd.to_datetime(f.index)
    return f


def roll_days(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """First trading day after each CL expiry, on the given trading calendar."""
    out = []
    s = pd.Series(1, index=days)
    for (y, m), _ in s.groupby([days.year, days.month]):
        d25 = pd.Timestamp(y, m, 25)
        base = d25 if d25 in days else days[days < d25][-1]
        before = days[days < base]
        if len(before) < 3:
            continue
        nxt = days[days > before[-3]]
        if len(nxt):
            out.append(nxt[0])
    return pd.DatetimeIndex(out)


def roll_gap(df: pd.DataFrame) -> pd.Series:
    """R_unadj - R_adj on roll days (simple returns), 0 elsewhere."""
    f = load_eia().reindex(df.index)
    days = df.index[(df.index >= "2008-06-01") & (df.index <= END)]
    rd = roll_days(days)
    r_un = f.F1 / f.F1.shift() - 1
    r_ad = f.F1 / f.F2.shift() - 1
    gap = (r_un - r_ad).where(df.index.isin(rd), 0.0)
    return gap.fillna(0.0)


def main():
    df, _, _ = load_dataset(ROOT)
    gap = roll_gap(df)
    daily, _ = A.load_runs(os.path.join(ROOT, "results", "final"))
    rows = []
    for m in daily:
        ret, pos = daily[m]["ret"], daily[m]["pos"]
        keep = ret.index <= END
        ret, pos = ret[keep], pos[keep]
        adj = ret.sub(pos.mul(gap.reindex(ret.index).fillna(0.0), axis=0))
        r0, r1 = ret.mean(axis=1).values, adj.mean(axis=1).values
        lo, hi = A.bootstrap_ci(r1, n_boot=1000)
        p = pos.mean(axis=1).values
        rows.append({"model": m, "sharpe_unadj": A.sharpe(r0), "sharpe_adj": A.sharpe(r1),
                     "adj_ci_lo": lo, "adj_ci_hi": hi,
                     "ann_ret_unadj": r0.mean() * 252, "ann_ret_adj": r1.mean() * 252,
                     "max_dd_adj": float(A.drawdown_series(r1).min()),
                     "exposure": float(np.abs(p).mean()),
                     "mean_pos_on_rolls": float(p[gap.reindex(ret.index).fillna(0).values != 0].mean())})
    out = pd.DataFrame(rows).set_index("model").sort_values("sharpe_adj", ascending=False)
    out["delta"] = out.sharpe_adj - out.sharpe_unadj
    out.to_csv(os.path.join(ROOT, "results", "final", "tables", "roll_adjusted.csv"))
    pd.set_option("display.width", 200)
    print(f"roll days in window: {(gap[(gap.index >= '2009-01-03') & (gap.index <= END)] != 0).sum()}, "
          f"total gap (simple) {gap[gap.index >= '2009-01-03'].sum():+.3f}")
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
