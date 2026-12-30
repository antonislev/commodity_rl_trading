"""
Theory of storage on WTI: do crude inventories explain the futures curve and
the carry rule's returns?

Explanatory analysis for the thesis (why carry works), and baseline B1 for the
planet agent.  Data: EIA weekly stocks (src/stocks.py, point-in-time: known at
the close of the Thursday after the week ends) and EIA futures 1-4.

  A  Contemporaneous: carry (12·ln F1/F2) on the seasonal stock deviation.
     Theory: low stocks -> backwardation (carry > 0), high stocks -> contango.
  B  Predictive: next-4-week front-month return and carry-rule return on the
     stock deviation, with and without carry as a control.
  C  Carry-rule returns by stock regime (descriptive).
  D  Stock-based sign rule, B1 (counted as 2 trials: US and Cushing).

Sampling: one observation per week, on the first trading day the new stocks are
known.  t-stats: Newey-West (HAC), 6 lags for 4-week overlapping targets.

    python experiments/crude_stocks.py
writes results/crude_stocks/*.csv and figures/fig_storage.{pdf,png}
"""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import analysis as A                                # noqa: E402
from src import sim2real as S                                # noqa: E402
from src.stocks import RELEASE_LAG_DAYS, load_weekly, stock_features  # noqa: E402

OUT = os.path.join(ROOT, "results", "crude_stocks")
END = "2024-04-05"                                 # EIA futures series end
H = 20                                             # 4-week horizon (trading days)


def hac(y, X, lags):
    X = sm.add_constant(pd.DataFrame(X))
    ok = y.notna() & X.notna().all(axis=1)
    m = sm.OLS(y[ok], X[ok]).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return m, int(ok.sum())


def main():
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    cfg = S.load_config(ROOT)
    real = S.real_market(ROOT).loc[:END]
    days = real.index
    st = stock_features(ROOT, days)
    df = real.join(st)
    lr = np.log1p(df["r"])
    k = S.vol_scale(df["r"].values, cfg["env"]["vol_target"])
    carry_ret = np.sign(df["carry"]).shift(1) * df["r"]                     # gross, unscaled
    df["fwd_ret"] = lr[::-1].rolling(H).sum()[::-1].shift(-1)               # r_{t+1..t+H}
    df["fwd_carry_ret"] = carry_ret[::-1].rolling(H).sum()[::-1].shift(-1)
    df["fwd_dcarry"] = df["carry"].shift(-H) - df["carry"]

    # weekly sample: first trading day on which each week's stocks are known
    w = load_weekly(ROOT)
    rel = pd.DatetimeIndex(w.index + pd.Timedelta(days=RELEASE_LAG_DAYS))
    pos = days.searchsorted(rel)
    sample = days[np.unique(pos[pos < len(days)])]
    wk = df.loc[sample]

    # ── A: contemporaneous theory of storage ────────────────────────────────
    rows = []
    for dev, start in (("us_dev", "1988-01-01"), ("cushing_dev", "2007-06-01")):
        for lo, hi in ((start, END), (start, "2008-12-31"), ("2009-01-01", END)):
            d = wk.loc[lo:hi]
            if d[dev].notna().sum() < 100:
                continue
            for y in ("carry", "slope"):
                m, n = hac(d[y], d[[dev]], 13)
                rows.append({"stocks": dev, "period": f"{d.index[0].year}-{d.index[-1].year}", "y": y, "n_weeks": n,
                             "beta": m.params[dev], "t": m.tvalues[dev], "r2": m.rsquared})
    tab_a = pd.DataFrame(rows)

    # ── B: predictive regressions ───────────────────────────────────────────
    rows = []
    for dev, start in (("us_dev", "1988-01-01"), ("cushing_dev", "2007-06-01")):
        for lo, hi in ((start, END), (start, "2008-12-31"), ("2009-01-01", END)):
            d = wk.loc[lo:hi]
            if d[dev].notna().sum() < 100:
                continue
            for y in ("fwd_ret", "fwd_carry_ret", "fwd_dcarry"):
                for ctrl in ([], ["carry"]):
                    m, n = hac(d[y], d[[dev] + ctrl], 6)
                    rows.append({"stocks": dev, "period": f"{d.index[0].year}-{d.index[-1].year}", "y": y,
                                 "control": "+carry" if ctrl else "-", "n_weeks": n,
                                 "beta": m.params[dev], "t": m.tvalues[dev],
                                 "beta_carry": m.params.get("carry", np.nan), "t_carry": m.tvalues.get("carry", np.nan),
                                 "r2": m.rsquared})
    tab_b = pd.DataFrame(rows)

    # ── C: carry-rule returns by stock regime (US deviation terciles, descriptive) ──
    daily = df.loc["1996-01-01":END].copy()
    cr = S.run_rule_on_real("carry_rule", real, cfg, "1996-01-01", END)["port_ret"]
    daily["carry_rule"] = cr
    daily["regime"] = pd.qcut(daily["us_dev"], 3, labels=["low stocks", "normal", "high stocks"])
    tab_c = daily.groupby("regime", observed=True).agg(
        days=("r", "size"), carry_mean=("carry", "mean"), pct_backwardation=("carry", lambda c: (c > 0).mean()),
        carry_rule_sharpe=("carry_rule", lambda r: A.sharpe(r.dropna().values)),
        carry_rule_ann_ret=("carry_rule", lambda r: r.mean() * 252),
        front_sharpe=("r", lambda r: A.sharpe(r.values)))

    # ── D: stock sign rules (B1) on the same accounting as the sim2real test ───
    rules = {}
    for dev in ("us_dev", "cushing_dev"):
        x = df[dev].values
        rules[f"stocks_{dev.split('_')[0]}"] = (lambda x: lambda t, p: (-np.sign(x[t]) if np.isfinite(x[t]) else 0.0) * k[t])(x)
    c, xu = df["carry"].values, df["us_dev"].values
    rules["carry_x_stocks"] = lambda t, p: 0.5 * (np.sign(c[t]) + (-np.sign(xu[t]) if np.isfinite(xu[t]) else 0.0)) * k[t]
    track = {n: S._replay(real, f, cfg, "1996-01-01", END)["port_ret"] for n, f in rules.items()}
    for n in ("carry_rule", "buy_hold"):
        track[n] = S.run_rule_on_real(n, real, cfg, "1996-01-01", END)["port_ret"]
    rows = []
    for n, r in track.items():
        row = {"rule": n}
        for lab, (lo, hi) in {"1996-2024": ("1996", END), "1996-2008": ("1996", "2008"), "2009-2024": ("2009", END),
                              "2010-2024 (Cushing era)": ("2010", END)}.items():
            row[f"SR {lab}"] = A.sharpe(r.loc[lo:hi].values)
        row["ci_lo"], row["ci_hi"] = A.bootstrap_ci(r.values)
        row["max_dd"] = A.metrics(r.values)["max_drawdown"]
        rows.append(row)
    tab_d = pd.DataFrame(rows).set_index("rule")
    lw = {n: A.sharpe_diff_test(track[n].values, track["carry_rule"].values)["p_value"]
          for n in rules}
    tab_d["p vs carry"] = pd.Series(lw)

    for name, t in (("A_storage_curve", tab_a), ("B_predictive", tab_b), ("C_carry_by_regime", tab_c),
                    ("D_stock_rules", tab_d)):
        t.to_csv(os.path.join(OUT, f"{name}.csv"))
    pd.set_option("display.width", 220)
    print("A  carry/slope on stock deviation (contemporaneous)\n", tab_a.round(3).to_string(), "\n")
    print("B  predictive (4 weeks)\n", tab_b.round(3).to_string(), "\n")
    print("C  carry rule by US stock regime, 1996-2024 (terciles, descriptive)\n", tab_c.round(3).to_string(), "\n")
    print("D  stock rules, real 1996-2024\n", tab_d.round(3).to_string())
    _figure(wk, tab_c)


def _figure(wk, tab_c):
    import matplotlib.pyplot as plt
    from src import plotting as P
    P.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw=dict(wspace=0.32))
    for ax, dev, lab, start in ((axes[0], "us_dev", "US commercial stocks", "1988"),
                                (axes[1], "cushing_dev", "Cushing stocks", "2007-06")):
        d = wk.loc[start:END, [dev, "carry"]].dropna()
        ax.scatter(d[dev] * 100, d["carry"] * 100, s=6, color=P.color("carry_rule"), alpha=.35, lw=0)
        b = pd.qcut(d[dev], 10)
        g = d.groupby(b, observed=True).mean()
        ax.plot(g[dev] * 100, g["carry"] * 100, "o-", color=P.INK, ms=5, lw=1.4, label="decile means")
        ax.axhline(0, color=P.INK_3, lw=0.8); ax.axvline(0, color=P.INK_3, lw=0.8)
        ax.set_xlabel(f"{lab}: % vs 5-year average"); ax.set_ylabel("Carry 12·ln(F1/F2), % p.a.")
        ax.set_ylim(np.nanpercentile(d["carry"] * 100, [1.5, 99.8]))
        ax.set_title(f"{lab.split()[0]} stocks vs carry, {d.index[0].year}–2024"); ax.legend(loc="upper right")
    ax = axes[2]
    x = np.arange(len(tab_c))
    ax.bar(x, tab_c["carry_rule_sharpe"], color=P.color("carry_rule"), width=0.6)
    for i, v in enumerate(tab_c["carry_rule_sharpe"]):
        ax.text(i, v + (0.03 if v >= 0 else -0.03), f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top")
    ax.set_xticks(x, [f"{r}\n{p:.0%} backw." for r, p in zip(tab_c.index, tab_c["pct_backwardation"])])
    ax.axhline(0, color=P.INK_3, lw=0.8); ax.grid(axis="x", visible=False)
    ax.set_ylabel("Carry-rule Sharpe"); ax.set_title("Carry rule by US stock tercile, 1996–2024")
    P.save(fig, "fig_storage", os.path.join(OUT, "figures"))


if __name__ == "__main__":
    main()
