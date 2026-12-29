"""
Sim-to-real carry agent (design: configs/sim2real.yaml, code: src/sim2real.py).

    python experiments/sim2real.py fit                  # generator + calibration check
    python experiments/sim2real.py train --algo ppo --seed 0
    python experiments/sim2real.py train-all            # every algo × seed in the config
    python experiments/sim2real.py validate             # calibration window 1986-95 only (safe)
    python experiments/sim2real.py evaluate             # ONE-SHOT real test (run once!)

Outputs in results/sim2real/:
  generator.json, calibration_check.csv, models/<algo>_seed<k>.zip,
  <agent>/seed<k>/split01.json   (load_runs-compatible daily track records)
  tables/test.csv, tables/subwindow_2009.csv, tables/calibration_window.csv
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import sim2real as S          # noqa: E402
from src import analysis as A          # noqa: E402

OUT = os.path.join(ROOT, "results", "sim2real")


def _gen(cfg):
    path = os.path.join(OUT, "generator.json")
    with open(path) as f:
        return S.CarryMarketGenerator.from_dict(json.load(f))


def cmd_fit(cfg):
    os.makedirs(OUT, exist_ok=True)
    real = S.real_market(ROOT)
    gen = S.CarryMarketGenerator.fit(real, cfg)
    with open(os.path.join(OUT, "generator.json"), "w") as f:
        json.dump(gen.to_dict(), f, indent=1)

    def facts(r, c):
        lr = np.log1p(r); cr = np.sign(c[:-1]) * r[1:]
        return {"vol": lr.std() * np.sqrt(252), "kurtosis": pd.Series(lr).kurt(),
                "carry_mean": c.mean(), "carry_sd": c.std(),
                "carry_ac1": np.corrcoef(c[:-1], c[1:])[0, 1],
                "carry_ac21": np.corrcoef(c[:-21], c[21:])[0, 1],
                "carry_rule_sr": cr.mean() / cr.std() * np.sqrt(252),
                "share_backwardation": (c > 0).mean()}
    cal = real.loc[cfg["calibration"]["start"]:cfg["calibration"]["end"]]
    rng = np.random.default_rng(12345)
    sims = pd.DataFrame([facts(p["r"], p["carry"]) for p in
                         (gen.sample_path(2520, gen.sample_world(rng), rng) for _ in range(500))])
    tab = pd.DataFrame({"real_calibration": pd.Series(facts(cal.r.values, cal.carry.values)),
                        "synth_p10": sims.quantile(0.1), "synth_median": sims.median(),
                        "synth_p90": sims.quantile(0.9)})
    tab.to_csv(os.path.join(OUT, "calibration_check.csv"))
    print(tab.round(3))


def cmd_train(cfg, algo, seed, timesteps=None):
    import torch as th
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv
    th.set_num_threads(1)
    gen = _gen(cfg)
    a = cfg["agents"][algo]
    n_envs = a["n_envs"]
    venv = DummyVecEnv([lambda i=i: S.SynthCarryEnv(gen, cfg, seed=1000 * seed + i) for i in range(n_envs)])
    venv.seed(seed)
    pk = dict(net_arch=list(a["net_arch"]))
    if algo == "ppo":
        model = PPO("MlpPolicy", venv, n_steps=a["n_steps"], batch_size=a["batch_size"],
                    learning_rate=a["learning_rate"], gamma=a["gamma"], gae_lambda=a["gae_lambda"],
                    ent_coef=a["ent_coef"], policy_kwargs=pk, seed=seed, verbose=0, device="cpu")
    else:
        model = SAC("MlpPolicy", venv, learning_rate=a["learning_rate"], gamma=a["gamma"],
                    batch_size=a["batch_size"], buffer_size=a["buffer_size"],
                    policy_kwargs=pk, seed=seed, verbose=0, device="cpu")
    t0 = time.time()
    model.learn(total_timesteps=int(timesteps or a["timesteps"]))
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    path = os.path.join(OUT, "models", f"{algo}_seed{seed}.zip")
    model.save(path)
    print(f"{algo} seed{seed}: {timesteps or a['timesteps']} steps in {(time.time()-t0)/60:.1f} min -> {path}",
          flush=True)
    return path


def _write_record(agent, seed, log, start, end):
    d = os.path.join(OUT, agent, f"seed{seed}")
    os.makedirs(d, exist_ok=True)
    rec = {"agent": agent, "seed": seed, "split": 1, "test_start": start, "test_end": end,
           "metrics": A.metrics(log.port_ret.values, log.position.values),
           "daily": {"date": [str(x.date()) for x in log.index],
                     "port_ret": log.port_ret.round(10).tolist(),
                     "position": log.position.round(6).tolist(),
                     "market_ret": log.market_ret.round(10).tolist()}}
    with open(os.path.join(d, "split01.json"), "w") as f:
        json.dump(rec, f)


def _table(logs, lo, hi):
    rows = []
    for name, seeds in logs.items():
        R = pd.DataFrame({k: v.port_ret for k, v in seeds.items()}).loc[lo:hi]
        P = pd.DataFrame({k: v.position for k, v in seeds.items()}).loc[lo:hi]
        r = R.mean(axis=1).values
        m = A.metrics(r, P.mean(axis=1).values)
        m["ci_lo"], m["ci_hi"] = A.bootstrap_ci(r, n_boot=2000)
        m["sharpe_seed_sd"] = float(np.std([A.sharpe(R[c].values) for c in R], ddof=1)) if R.shape[1] > 1 else np.nan
        rows.append(pd.Series(m, name=name))
    return pd.DataFrame(rows)


def cmd_evaluate(cfg):
    from stable_baselines3 import PPO, SAC
    real = S.real_market(ROOT)
    t0, t1 = cfg["test"]["start"], cfg["test"]["end"]
    c0, c1 = cfg["calibration"]["start"], cfg["calibration"]["end"]
    logs, cal_logs = {}, {}
    for name in cfg["baselines"]:
        logs[name] = {0: S.run_rule_on_real(name, real, cfg, t0, t1)}
        cal_logs[name] = {0: S.run_rule_on_real(name, real, cfg, "1986-01-02", c1)}
        _write_record(name, 0, logs[name][0], t0, t1)
    for algo, cls in (("ppo", PPO), ("sac", SAC)):
        agent = f"sim2real_{algo}"
        logs[agent], cal_logs[agent] = {}, {}
        for seed in cfg["agents"]["seeds"]:
            path = os.path.join(OUT, "models", f"{algo}_seed{seed}.zip")
            if not os.path.exists(path):
                continue
            model = cls.load(path, device="cpu")
            logs[agent][seed] = S.run_policy_on_real(model, real, cfg, t0, t1)
            cal_logs[agent][seed] = S.run_policy_on_real(model, real, cfg, "1986-01-02", c1)
            _write_record(agent, seed, logs[agent][seed], t0, t1)
        if not logs[agent]:
            del logs[agent], cal_logs[agent]
    # equal-weight PPO+SAC ensemble (positions averaged per seed pair)
    if "sim2real_ppo" in logs and "sim2real_sac" in logs:
        ens = {}
        for sd in set(logs["sim2real_ppo"]) & set(logs["sim2real_sac"]):
            a, b = logs["sim2real_ppo"][sd], logs["sim2real_sac"][sd]
            ens[sd] = pd.DataFrame({"position": (a.position + b.position) / 2,
                                    "market_ret": a.market_ret,
                                    "port_ret": (a.port_ret + b.port_ret) / 2})
            _write_record("sim2real_ens", sd, ens[sd], t0, t1)
        logs["sim2real_ens"] = ens
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    cols = ["sharpe", "ci_lo", "ci_hi", "sharpe_seed_sd", "ann_return", "ann_vol", "max_drawdown",
            "calmar", "exposure"]
    pd.set_option("display.width", 200)
    for tag, L, lo, hi in (("test", logs, t0, t1), ("subwindow_2009", logs, *cfg["subwindows"]["thesis_oos"]),
                           ("calibration_window", cal_logs, "1986-01-02", c1)):
        tab = _table(L, lo, hi)
        tab.to_csv(os.path.join(OUT, "tables", f"{tag}.csv"))
        print(f"\n== {tag} ({lo} → {hi})")
        print(tab[[c for c in cols if c in tab]].round(3).to_string())
    # Ledoit-Wolf vs buy & hold on the full test
    bh = pd.concat([v.port_ret for v in logs["buy_hold"].values()], axis=1).mean(axis=1)
    print("\nvs buy & hold (Ledoit-Wolf, test window):")
    for name, seeds in logs.items():
        if name == "buy_hold":
            continue
        r = pd.concat([v.port_ret for v in seeds.values()], axis=1).mean(axis=1)
        j = r.index.intersection(bh.index)
        t = A.sharpe_diff_test(r.loc[j].values, bh.loc[j].values)
        print(f"  {name:14s} ΔSR {t['diff_ann']:+.2f}  p={t['p_value']:.3f}")


def cmd_validate(cfg):
    """Models and rules on the calibration window only (never the test)."""
    from stable_baselines3 import PPO, SAC
    real = S.real_market(ROOT)
    lo, hi = "1986-01-02", cfg["calibration"]["end"]
    logs = {n: {0: S.run_rule_on_real(n, real, cfg, lo, hi)} for n in cfg["baselines"]}
    for algo, cls in (("ppo", PPO), ("sac", SAC)):
        seeds = {}
        for seed in cfg["agents"]["seeds"]:
            path = os.path.join(OUT, "models", f"{algo}_seed{seed}.zip")
            if os.path.exists(path):
                seeds[seed] = S.run_policy_on_real(cls.load(path, device="cpu"), real, cfg, lo, hi)
        if seeds:
            logs[f"sim2real_{algo}"] = seeds
    tab = _table(logs, lo, hi)
    pd.set_option("display.width", 200)
    print(tab[["sharpe", "ci_lo", "ci_hi", "ann_return", "ann_vol", "max_drawdown", "exposure"]].round(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "train", "train-all", "validate", "evaluate"])
    ap.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=None, help="override (smoke tests only)")
    args = ap.parse_args()
    cfg = S.load_config(ROOT)
    if args.cmd == "fit":
        cmd_fit(cfg)
    elif args.cmd == "train":
        cmd_train(cfg, args.algo, args.seed, args.timesteps)
    elif args.cmd == "train-all":
        from concurrent.futures import ProcessPoolExecutor
        jobs = [(a, s) for a in ("ppo", "sac") for s in cfg["agents"]["seeds"]]
        with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
            for f in [pool.submit(cmd_train, cfg, a, s, args.timesteps) for a, s in jobs]:
                f.result()
    elif args.cmd == "validate":
        cmd_validate(cfg)
    else:
        cmd_evaluate(cfg)


if __name__ == "__main__":
    main()
