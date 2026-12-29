"""
Go / no-go check for real futures-curve features (EIA NYMEX contracts 1-4).

Question: do term-structure signals that the literature documents for
commodities (carry / basis; Koijen et al. 2018, Gorton et al. 2013, Boons &
Prado 2019) carry out-of-sample information for WTI over our test windows,
where the price/volatility forecasters had none?

No fitting is involved: each signal's sign is fixed by theory (backwardation
→ long), so every test window is a clean out-of-sample evaluation.

Signals (known at the close of day t, from EIA settles):
  carry_1_2     ln(F1/F2) × 12          annualised front spread (backwardation > 0)
  slope_1_4     ln(F1/F4) × 4           annualised 1→4 month slope
  basis_mom     252-day change of ln(F1/F2)  (proxy of Boons-Prado basis momentum)
  proxy_carry   the existing 'carry_signal_21d' feature (momentum-based proxy), for comparison

Target: investable front-month return (roll gaps removed, see
experiments/roll_adjustment.py).
Evaluated on the 31 test windows (2009-01 → 2024-04, EIA series ends 2024-04-05):
  rank IC vs next-day return and vs next-21-day return, per window; mean and t
  a vectorised 10 %-vol-target sign rule (6 bp per unit traded) with the
  TSMOM-12M rule computed the same way as reference.

    python experiments/curve_gate.py
writes results/final/tables/curve_gate_ic.csv and curve_gate_rules.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import analysis as A                           # noqa: E402
from src.data import load_dataset                       # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from roll_adjustment import roll_gap                    # noqa: E402

EIA = os.path.join(ROOT, "data", "raw", "eia")
COST = 6e-4


def load_eia() -> pd.DataFrame:
    out = {}
    for k in (1, 2, 3, 4):
        d = pd.read_excel(os.path.join(EIA, f"RCLC{k}d.xls"), sheet_name="Data 1", skiprows=2)
        out[f"F{k}"] = d.set_index(d.columns[0]).iloc[:, 0]
    f = pd.DataFrame(out)
    f.index = pd.to_datetime(f.index)
    return f.where(f > 0)                                 # Apr-2020 negative settle → NaN


def main():
    df, _, splits = load_dataset(ROOT)
    f = load_eia().reindex(df.index).ffill(limit=3)       # same trading calendar, causal fill
    sig = pd.DataFrame(index=df.index)
    sig["carry_1_2"] = np.log(f.F1 / f.F2) * 12
    sig["slope_1_4"] = np.log(f.F1 / f.F4) * 4
    sig["basis_mom"] = np.log(f.F1 / f.F2).diff(252)
    sig["proxy_carry"] = df["carry_signal_21d"]
    # Target = investable (roll-adjusted) return: the raw CL=F series jumps by
    # ln(F2/F1) on each roll, which is mechanically equal to minus the carry
    # signal and would produce a spurious negative IC.
    r = np.log1p(np.expm1(df["log_return"]) - roll_gap(df))
    y1 = r.shift(-1)                                      # return of day t+1
    y21 = r[::-1].rolling(21).sum()[::-1].shift(-1)       # t+1 … t+21

    print("corr(real carry, proxy carry) =",
          round(sig[["carry_1_2", "proxy_carry"]].dropna().corr().iloc[0, 1], 3))

    rows = []
    for k, sp in enumerate(splits):
        if sp["test_start"].year < 2009:
            continue
        w = (df.index >= sp["test_start"]) & (df.index < sp["test_end"])
        for s in sig.columns:
            for h, y in (("1d", y1), ("21d", y21)):
                x, t = sig.loc[w, s], y[w]
                ok = x.notna() & t.notna()
                if ok.sum() < 30:
                    continue
                rows.append({"split": k + 1, "signal": s, "horizon": h,
                             "ic": spearmanr(x[ok], t[ok])[0]})
    ic = pd.DataFrame(rows)
    ic.to_csv(os.path.join(ROOT, "results", "final", "tables", "curve_gate_ic.csv"), index=False)
    s = ic.groupby(["signal", "horizon"]).ic.agg(["mean", "std", "count"])
    s["t"] = s["mean"] / s["std"] * np.sqrt(s["count"])
    s["share_pos"] = ic.groupby(["signal", "horizon"]).ic.apply(lambda v: (v > 0).mean())

    # Vectorised sign rules, 10 % vol target, on the evaluated window only.
    oos = (df.index >= "2009-01-03") & (df.index <= "2024-04-05")
    vol = df["realized_vol_63d"].clip(lower=0.05)
    simple = np.expm1(r)
    rules = {
        "carry_1_2": np.sign(sig.carry_1_2),
        "slope_1_4": np.sign(sig.slope_1_4),
        "basis_mom": np.sign(sig.basis_mom),
        "tsmom_12m (ref)": np.sign(df["momentum_12m"]),
        "long only (ref)": pd.Series(1.0, index=df.index),
    }
    rr = []
    for name, d in rules.items():
        pos = (d * np.minimum(1.0, 0.10 / vol)).fillna(0)
        pnl = (pos.shift(1) * simple - COST * pos.diff().abs().shift(1)).fillna(0)[oos]
        lo, hi = A.bootstrap_ci(pnl.values, n_boot=1000)
        rr.append({"rule": name, "sharpe": A.sharpe(pnl.values), "ci_lo": lo, "ci_hi": hi,
                   "ann_return": pnl.mean() * 252, "exposure": pos[oos].abs().mean(),
                   "pct_long": float((pos[oos] > 0).mean())})
    rr = pd.DataFrame(rr)
    rr.to_csv(os.path.join(ROOT, "results", "final", "tables", "curve_gate_rules.csv"), index=False)

    pd.set_option("display.width", 200)
    print(s.round(3), "\n")
    print(rr.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
