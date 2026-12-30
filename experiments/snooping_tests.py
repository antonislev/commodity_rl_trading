"""
Data-snooping-robust tests over every strategy in results/final.

  PBO (CSCV)  - over all (model, seed) configurations: is picking the best
                backtest a reliable way to pick the best strategy?
  SPA         - Hansen (2005): does ANY strategy beat buy & hold (and the
                vol-targeted buy & hold), after accounting for the search?
  MCS         - Hansen-Lunde-Nason (2011): which strategies are statistically
                indistinguishable from the best?

SPA/MCS compare vol-normalised daily returns (each track record scaled to
10 % annual vol), so they test Sharpe-type performance and are not driven by
the very different risk levels.  Point estimates use the seed average.

    python experiments/snooping_tests.py
writes results/final/tables/{pbo,spa,mcs}.csv
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import analysis as A                           # noqa: E402

from src.pipelines import RULES                      # noqa: E402  (seed-free rule baselines)


def main(n_boot: int = 2000, n_blocks: int = 16):
    daily, _ = A.load_runs(os.path.join(ROOT, "results", "final"))
    tab = os.path.join(ROOT, "results", "final", "tables")
    models = sorted(daily)

    # ── PBO over (model, seed) configurations ────────────────────────────────
    cols = {}
    for m in models:
        ret = daily[m]["ret"]
        for s in (ret.columns[:1] if m in RULES else ret.columns):   # rules are seed-free
            cols[f"{m}/s{s}"] = ret[s]
    R = pd.DataFrame(cols).dropna()
    res = A.pbo_cscv(R.values, n_blocks=n_blocks)
    rl = [c for c in R.columns if c.split("/")[0] not in RULES]
    res_rl = A.pbo_cscv(R[rl].values, n_blocks=n_blocks)
    pbo = pd.DataFrame([
        {"universe": "all configurations", "n_configs": res["n_configs"], "pbo": res["pbo"],
         "p_oos_loss": res["p_oos_loss"], "degradation_slope": res["degradation_slope"],
         "median_sr_oos_of_is_winner": float(np.median(res["sr_oos_best"]))},
        {"universe": "RL / forecast agents only", "n_configs": res_rl["n_configs"], "pbo": res_rl["pbo"],
         "p_oos_loss": res_rl["p_oos_loss"], "degradation_slope": res_rl["degradation_slope"],
         "median_sr_oos_of_is_winner": float(np.median(res_rl["sr_oos_best"]))},
    ])
    pbo.to_csv(os.path.join(tab, "pbo.csv"), index=False)
    np.savez(os.path.join(tab, "pbo_logits.npz"), all=res["logits"], rl=res_rl["logits"],
             sr_is=res["sr_is_best"], sr_oos=res["sr_oos_best"])

    # ── SPA against two benchmarks ───────────────────────────────────────────
    M = pd.DataFrame({m: daily[m]["ret"].mean(axis=1) for m in models}).dropna()
    Z = pd.DataFrame(A.vol_normalise(M.values), index=M.index, columns=M.columns)
    rows = []
    for bench in ("buy_hold", "bh_voltarget"):
        if bench not in Z:
            continue
        others = [m for m in models if m != bench]
        r = A.spa_test(Z[others].values, Z[bench].values, n_boot=n_boot)
        best = others[int(np.argmax(r["t_individual"]))]
        rows.append({"benchmark": bench, "n_models": len(others), "best_model": best,
                     "t_stat": r["t_stat"], "p_consistent": r["p_c"],
                     "p_lower": r["p_l"], "p_upper_RC": r["p_u"]})
    spa = pd.DataFrame(rows)
    spa.to_csv(os.path.join(tab, "spa.csv"), index=False)

    # ── MCS (loss = − vol-normalised return) ─────────────────────────────────
    mcs = A.model_confidence_set(-Z.values, list(Z.columns), alpha=0.10, n_boot=n_boot)
    mcs["sharpe"] = [A.sharpe(M[m].values) for m in mcs.model]
    mcs.to_csv(os.path.join(tab, "mcs.csv"), index=False)

    pd.set_option("display.width", 200)
    print(pbo.round(3).to_string(index=False), "\n")
    print(spa.round(3).to_string(index=False), "\n")
    print(mcs.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
