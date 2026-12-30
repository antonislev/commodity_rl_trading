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
Since the fix in src/data.py the runs in results/final are trained and
evaluated on roll-adjusted returns; this script restates the pre-fix runs
archived in archive/results/prefix_roll.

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
from src.data import cl_roll_days, load_dataset, load_eia_curve   # noqa: E402

END = "2024-04-05"
PREFIX_DIR = os.path.join(ROOT, "archive", "results", "prefix_roll")


def roll_gap(df: pd.DataFrame) -> pd.Series:
    """R_unadj - R_adj on roll days (simple returns), 0 elsewhere."""
    f = load_eia_curve(ROOT).reindex(df.index)
    days = df.index[(df.index >= "2008-06-01") & (df.index <= END)]
    rd = cl_roll_days(days)
    r_un = f.F1 / f.F1.shift() - 1
    r_ad = f.F1 / f.F2.shift() - 1
    gap = (r_un - r_ad).where(df.index.isin(rd), 0.0)
    return gap.fillna(0.0)


def main():
    df, _, _ = load_dataset(ROOT, roll_adjust=False)
    gap = roll_gap(df)
    daily, _ = A.load_runs(PREFIX_DIR)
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
    out.to_csv(os.path.join(PREFIX_DIR, "tables", "roll_adjusted.csv"))
    pd.set_option("display.width", 200)
    print(f"roll days in window: {(gap[(gap.index >= '2009-01-03') & (gap.index <= END)] != 0).sum()}, "
          f"total gap (simple) {gap[gap.index >= '2009-01-03'].sum():+.3f}")
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
