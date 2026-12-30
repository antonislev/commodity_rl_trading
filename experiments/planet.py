"""
Planet agent (crude) - experiment runner.  Design: configs/planet.yaml,
planet/README.md.  The holdout (2019-01 on) is locked in src/planet/data.py.

  python experiments/planet.py calibrate            # ABC on 1991-2008 + yearly refits 2004..2018
  python experiments/planet.py curves               # planet curve on every weekly date 2004-2018
  python experiments/planet.py gate-a               # primary metric on development 2009-2018

Outputs in results/planet/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.planet.data import PlanetData                       # noqa: E402

OUT = os.path.join(ROOT, "results", "planet")
CAL_START = "1991-01-01"


def cmd_calibrate(args):
    from src.planet.calibrate import abc
    D = PlanetData(ROOT)
    cfg = D.cfg
    os.makedirs(os.path.join(OUT, "planets"), exist_ok=True)
    years = [int(cfg["periods"]["calibration"][1][:4])] if args.only_base else \
        list(range(2003, int(cfg["periods"]["development"][1][:4])))
    for y in years:                                           # planets used during year y+1
        path = os.path.join(OUT, "planets", f"planets_until_{y}.json")
        if os.path.exists(path) and not args.force:
            print(f"{y}: exists"); continue
        t0 = time.time()
        phys = D.physical(f"{y}-12-31").loc[CAL_START:]
        res = abc(phys, cfg, seed=y, workers=args.workers)
        with open(path, "w") as f:
            json.dump(res, f)
        k = res["kept"]
        print(f"until {y}: {res['n_valid']} valid, kept {len(k)}, dist best {k[0]['dist']:.1f} "
              f"median kept {np.median([r['dist'] for r in k]):.1f}  ({time.time()-t0:.0f}s)", flush=True)
        if y == years[0] or args.verbose:
            tgt = pd.Series(res["target"])
            sim = pd.DataFrame([{m: r[f"sim_{m}"] for m in tgt.index} for r in k]).median()
            print(pd.DataFrame({"data": tgt, "se": pd.Series(res["se"]), "kept median": sim}).round(4).to_string())
            th = pd.DataFrame([r["theta"] for r in k]).drop(columns=["m", "d", "beta"])
            print(th.describe().loc[["mean", "min", "max"]].round(4).to_string())


def cmd_curves(args):
    from src.planet.signal import planet_curves
    D = PlanetData(ROOT)
    t0 = time.time()
    cur = planet_curves(ROOT, D.cfg["signal"]["premium_warmup_start"], D.cfg["periods"]["development"][1],
                        workers=args.workers)
    cur.to_pickle(os.path.join(OUT, "curves.pkl"))
    print(f"{len(cur)} weekly planet curves ({time.time()-t0:.0f}s)")
    print(cur[[c for c in cur.columns if not c.startswith("_")]].describe().round(4).to_string())


def gate_a_table(df: pd.DataFrame, cfg, signal_col="z", n_boot=None, seed=0):
    """Pooled regression of the 4-week tracked-spread change on -z plus B1-B4,
    over both spreads; s.e. by a 13-week block bootstrap over weeks."""
    import statsmodels.api as sm
    from src.planet.signal import SPREADS
    bs = cfg["signal"]["bootstrap"]
    n_boot = n_boot or bs["n_boot"]
    stack = []
    for k in SPREADS:
        d = pd.DataFrame({"y": df[f"dmkt_{k}"], "signal": -df[f"{signal_col}_{k}"], "us_dev": df["us_dev"],
                          "carry_level": df[f"mkt_{k}"], "spread_mr": df[f"spread_mr_{k}"],
                          "trend_12m": df["trend_12m"], "spread": k}, index=df.index)
        stack.append(d)
    st = pd.concat(stack).dropna()
    X_cols = ["signal", "us_dev", "carry_level", "spread_mr", "trend_12m"]

    def fit(d):
        X = sm.add_constant(d[X_cols].astype(float))
        X["is_34"] = (d["spread"] == "3_4").astype(float)
        return sm.OLS(d["y"].astype(float), X).fit()
    full = fit(st)
    weeks = st.index.unique().sort_values()
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(weeks) / bs["block_weeks"]))
    coefs = []
    by_week = {w: g for w, g in st.groupby(level=0)}
    for _ in range(n_boot):
        starts = rng.integers(0, len(weeks) - bs["block_weeks"], nb)
        wk = np.concatenate([weeks[a:a + bs["block_weeks"]] for a in starts])
        coefs.append(fit(pd.concat([by_week[w] for w in wk])).params["signal"])
    se = float(np.std(coefs, ddof=1))
    years = {}
    for y, g in st.groupby(st.index.year):
        years[y] = fit(g).params["signal"]
    return {"coef": float(full.params["signal"]), "se_boot": se, "t_boot": float(full.params["signal"] / se),
            "t_ols": float(full.tvalues["signal"]), "n_obs": len(st), "n_weeks": len(weeks),
            "years": years, "positive_years": int(sum(v > 0 for v in years.values())), "params": full.params.to_dict()}


def cmd_gate_a(args):
    from src.planet.signal import add_gap, market_panel
    from src.stocks import stock_features
    D = PlanetData(ROOT)
    cfg = D.cfg
    cur = pd.read_pickle(os.path.join(OUT, "curves.pkl"))
    mkt = market_panel(ROOT, cur.index, cfg["signal"]["horizon_weeks"])
    df = add_gap(cur, mkt, cfg)
    df["us_dev"] = stock_features(ROOT, df.index)["us_dev"]
    df.drop(columns=[c for c in df.columns if c.startswith("_")]).to_csv(os.path.join(OUT, "signal_panel.csv"))
    dev = df.loc[cfg["periods"]["development"][0]:cfg["periods"]["development"][1]]
    res = gate_a_table(dev, cfg)
    g = cfg["gates"]["A"]
    passed = res["t_boot"] >= g["min_t"] and res["positive_years"] >= g["min_positive_years"]
    res["passed"] = bool(passed)
    with open(os.path.join(OUT, "gate_a.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(f"GATE A  coef on -z = {res['coef']:+.5f}  bootstrap t = {res['t_boot']:+.2f} (OLS t {res['t_ols']:+.2f})  "
          f"n = {res['n_obs']} ({res['n_weeks']} weeks)")
    print("  by year:", {y: round(v, 5) for y, v in res["years"].items()},
          f"-> positive {res['positive_years']}/{len(res['years'])}")
    print("  controls:", {k: round(v, 5) for k, v in res["params"].items()})
    print(f"  pass rule: t >= {g['min_t']} and >= {g['min_positive_years']}/{g['of_years']} positive years  ->  "
          f"{'PASS' if passed else 'FAIL'}")
    # descriptive: model vs market spreads
    for k in ("2_3", "3_4"):
        print(f"  {k}: corr(model, market) = {dev[f'model_{k}'].corr(dev[f'mkt_{k}']):+.2f}; "
              f"mean market {dev[f'mkt_{k}'].mean():+.4f}, model {dev[f'model_{k}'].mean():+.4f}; "
              f"|z|>1 share {(dev[f'z_{k}'].abs() > 1).mean():.2f}")


def gate_b_eval(net, test_sols, device, n_states=500, seed=123):
    """Critic prices vs the exact solution on held-out planets: half visited
    states (from the exact policy's simulation), half uniform stocks; shock on
    the Rouwenhorst grid so the exact price needs no interpolation in x."""
    import torch
    from src.planet import critic as C
    from src.planet import model as M
    rng = np.random.default_rng(seed)
    pool = C.PlanetPool([s.theta for s in test_sols], test_sols[0].xgrid.size, device)
    rows = []
    per = int(np.ceil(n_states / len(test_sols)))
    for j, sol in enumerate(test_sols):
        th = sol.theta
        sim = M.simulate(sol, 52 * 60, np.random.default_rng(seed + j))
        p_sd = float(sim["p"][:, 0].std())
        visited = sim["s"][rng.integers(0, len(sim["s"]), per // 2), 0]
        uniform = rng.uniform(th.kappa_lo, th.kappa_hi, per - per // 2)
        s = np.concatenate([visited, uniform])
        w = rng.integers(0, 52, per); xi = rng.integers(0, sol.xgrid.size, per)
        x = sol.xgrid[xi]
        a = sol.availability(w, s, x)
        p_exact = sol.price(w, a, x)
        s_exact = sol.stock_next(w, a, x)
        t = lambda v, dt=torch.float32: torch.tensor(v, dtype=dt, device=device)
        sp, p = C.solve_stage(net, pool, t(np.full(per, j), torch.long), t(s), t(w, torch.long), t(xi, torch.long))
        rows.append(pd.DataFrame({"planet": j, "p_exact": p_exact, "p_critic": p.cpu().numpy(), "p_sd": p_sd,
                                  "s_exact": s_exact, "s_critic": sp.cpu().numpy(),
                                  "kind": ["visited"] * (per // 2) + ["uniform"] * (per - per // 2)}))
    df = pd.concat(rows, ignore_index=True)
    df["err_frac_sd"] = (df.p_critic - df.p_exact).abs() / df.p_sd
    per_planet = df.groupby("planet").apply(lambda g: np.sqrt(((g.p_critic - g.p_exact) ** 2).mean()) / g.p_sd.iloc[0])
    return df, per_planet


def cmd_critic(args):
    import torch
    from src.planet import critic as C
    from src.planet import model as M
    D = PlanetData(ROOT)
    cfg = D.cfg
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    with open(os.path.join(OUT, "planets", "planets_until_2008.json")) as f:
        base = json.load(f)
    test = [M.Theta.from_dict(r["theta"]) for r in base["kept"]]
    rng = np.random.default_rng(7)
    mc = cfg["model"]
    pool_thetas = [M.sample_theta(mc["prior"], rng, test[0].d, test[0].m, mc["beta"]) for _ in range(args.pool)]
    pool = C.PlanetPool(pool_thetas, mc["grid"]["n_x"], device)
    g = mc["grid"]
    test_sols = [M.solve(th, g["n_s"], g["n_a"], g["n_x"], g["max_cycles"], g["tol"]) for th in test]
    steps = args.steps or cfg["critic"]["steps"]
    curve = []
    t0 = time.time()

    def cb(step, net, h):
        if step % args.eval_every == 0 or step == steps:
            _, pp = gate_b_eval(net, test_sols, device)
            curve.append({**h, "rmse_frac_sd_mean": float(pp.mean()), "rmse_frac_sd_max": float(pp.max())})
            print(f"step {step:>7}  loss {h['loss']:.4f}  price RMSE / sd: mean {pp.mean():.3f}  max {pp.max():.3f}"
                  f"  ({time.time()-t0:.0f}s)", flush=True)
    net, hist = C.train(pool, cfg, device, steps, log_every=1000, seed=args.seed, callback=cb)
    torch.save(net.state_dict(), os.path.join(OUT, f"critic_seed{args.seed}.pt"))
    df, pp = gate_b_eval(net, test_sols, device)
    df.to_csv(os.path.join(OUT, f"gate_b_states_seed{args.seed}.csv"), index=False)
    pd.DataFrame(curve).to_csv(os.path.join(OUT, f"critic_curve_seed{args.seed}.csv"), index=False)
    gb = cfg["gates"]["B"]
    res = {"rmse_frac_sd_mean": float(pp.mean()), "rmse_frac_sd_max": float(pp.max()),
           "median_abs_err_frac_sd": float(df.err_frac_sd.median()),
           "policy_mae": float((df.s_critic - df.s_exact).abs().mean()),
           "by_kind": df.groupby("kind").err_frac_sd.mean().to_dict(), "steps": steps}
    res["passed"] = bool(res["rmse_frac_sd_mean"] <= gb["max_price_err_frac_sd"])
    with open(os.path.join(OUT, f"gate_b_seed{args.seed}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    print("GATE B", "PASS" if res["passed"] else "FAIL")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--workers", type=int, default=14)
    c.add_argument("--only-base", action="store_true", help="only the 1991-2008 calibration")
    c.add_argument("--force", action="store_true")
    c.add_argument("--verbose", action="store_true")
    c = sub.add_parser("curves")
    c.add_argument("--workers", type=int, default=14)
    sub.add_parser("gate-a")
    c = sub.add_parser("critic")
    c.add_argument("--steps", type=int, default=None)
    c.add_argument("--pool", type=int, default=4096)
    c.add_argument("--eval-every", type=int, default=10000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    {"calibrate": cmd_calibrate, "curves": cmd_curves, "gate-a": cmd_gate_a, "critic": cmd_critic}[args.cmd](args)


if __name__ == "__main__":
    main()
