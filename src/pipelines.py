"""
Leak-free walk-forward pipelines (thesis final experiments).

One function per agent family; each trains on a split's training window and
returns a record with the *daily* test-period returns, so all statistics
(Sharpe, bootstrap CIs, paired tests, deflated Sharpe) are computed later
from aligned daily data rather than from per-split summaries.

Agents
------
  buy_hold        always long 1.0
  momentum        sign of 21-day momentum
  vol_momentum    sign of 63-day momentum, scaled to 10 % annualised vol
  std_ppo         SB3 PPO MlpPolicy on the raw (60 × 47 + 5) window
  v3_naive        the NB08 hybrid pipeline (forecasters → HMM → ensemble →
                  constraint PPO + risk layers), forecasts on the training
                  window are in-sample, as in the original thesis code.
  kelly_rule      the same pipeline with PPO removed: position =
                  sign(μ) · min(1, regime_cap · |μ/σ²|) through the same risk
                  layers.  The no-RL ablation: what does PPO add?

  Phase 3 (src/skill.py — skill-calibrated training)
  oof_ppo         v3 constraint-PPO trained on out-of-fold forecasts, with the
                  causal skill feature (ablation: no skill randomisation)
  skill_ppo       oof_ppo + forecast-skill randomisation   (proposed)
  skill_sac       same env as skill_ppo, SAC with an MLP policy (proposed)

Causality guarantees (vs. the original notebooks)
-------------------------------------------------
  * HMM regime probabilities are forward-filtered (no smoothing).
  * Test-period forecasts/regimes run over train history + test as one
    sequence and only the test rows are kept.
  * Every test day is traded (lookback history comes from the train window).
  * No drawdown termination at test time.
"""

from __future__ import annotations

import io
import contextlib
import time
from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd
import torch as th

from src.environment import WalkForwardEnvFactory

MIN_TRAIN_DAYS = 756
TIMESTEPS_MIN, TIMESTEPS_MAX, TIMESTEPS_PER_DAY = 200_000, 600_000, 80


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

class _Quiet:
    """Silence stdout/stderr (hmmlearn / arch / SB3 chatter)."""
    def __init__(self, buf):
        self._r1 = contextlib.redirect_stdout(buf)
        self._r2 = contextlib.redirect_stderr(buf)

    def __enter__(self):
        self._r1.__enter__(); self._r2.__enter__()

    def __exit__(self, *a):
        self._r2.__exit__(*a); self._r1.__exit__(*a)


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    th.manual_seed(seed)


def timesteps_for(train_days: int, scale: float = 1.0) -> int:
    ts = int(np.clip(train_days * TIMESTEPS_PER_DAY, TIMESTEPS_MIN, TIMESTEPS_MAX))
    return max(int(ts * scale), 2_048)


def rollout(env, base_env, act: Callable[[np.ndarray], np.ndarray]) -> pd.DataFrame:
    """
    Run one deterministic episode on a test env and log each day.

    Row d's return is realised by the position held *into* row d, so each
    log line is (date_d, position_held, market_ret_d, portfolio_ret_d).
    Only rows on/after the split's test_start are kept by the caller.
    """
    obs, _ = env.reset(seed=0)
    rows = []
    done = False
    while not done:
        d = base_env.start_idx + base_env.lookback + base_env.current_step
        pos_held = float(base_env.position)
        obs, _, term, trunc, _ = env.step(act(obs))
        rows.append((base_env.df.index[d], pos_held,
                     float(base_env.pnl_arr[d]), float(base_env.return_history[-1]),
                     float(base_env.position)))
        done = term or trunc
    return pd.DataFrame(rows, columns=["date", "position_held", "market_ret",
                                       "port_ret", "position_new"]).set_index("date")


def daily_metrics(r: np.ndarray, positions: Optional[np.ndarray] = None) -> Dict[str, float]:
    r = np.asarray(r, dtype=np.float64)
    if len(r) < 2:
        return {}
    sd = r.std(ddof=1)
    wealth = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    neg = r[r < 0]
    out = {
        "n_days":       int(len(r)),
        "sharpe":       float(r.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0,
        "ann_return":   float(r.mean() * 252),
        "ann_vol":      float(sd * np.sqrt(252)),
        "total_return": float(wealth[-1] - 1.0),
        "max_drawdown": float((wealth / peak - 1.0).min()),
        "sortino":      float(r.mean() / neg.std(ddof=1) * np.sqrt(252)) if len(neg) > 1 and neg.std(ddof=1) > 0 else 0.0,
        "hit_rate":     float((r[r != 0] > 0).mean()) if (r != 0).any() else 0.0,
    }
    if positions is not None:
        p = np.asarray(positions, dtype=np.float64)
        out["mean_abs_position"] = float(np.abs(p).mean())
        out["turnover"] = float(np.abs(np.diff(np.concatenate([[0.0], p]))).mean())
    return out


def _finish(record: Dict[str, Any], log: pd.DataFrame, test_start) -> Dict[str, Any]:
    log = log[log.index >= test_start]
    record["metrics"] = daily_metrics(log["port_ret"].values, log["position_held"].values)
    record["daily"] = {
        "date":     [str(d.date()) for d in log.index],
        "port_ret": log["port_ret"].round(10).tolist(),
        "position": log["position_held"].round(6).tolist(),
        "market_ret": log["market_ret"].round(10).tolist(),
    }
    return record


# ─────────────────────────────────────────────────────────────────────────────
# Rule-based baselines
# ─────────────────────────────────────────────────────────────────────────────

RULES = ("buy_hold", "momentum", "vol_momentum", "tsmom_12m", "bh_voltarget", "carry_rule")


def _rule_policy(name: str, base_env) -> Callable:
    df = base_env.df

    def act(_obs):
        d = base_env.start_idx + base_env.lookback + base_env.current_step
        row = df.iloc[d]                      # known at the close of row d
        if name == "buy_hold":
            pos = 1.0
        elif name == "momentum":
            pos = float(np.sign(row["momentum_1m"]))
        elif name == "vol_momentum":
            vol = max(float(row["realized_vol_21d"]), 0.05)
            pos = float(np.sign(row["momentum_3m"])) * min(1.0, 0.10 / vol)
        elif name == "tsmom_12m":
            # Moskowitz, Ooi & Pedersen (2012): sign of the 12-month return,
            # scaled to a 10 % volatility target (63-day realised vol).
            vol = max(float(row["realized_vol_63d"]), 0.05)
            pos = float(np.sign(row["momentum_12m"])) * min(1.0, 0.10 / vol)
        elif name == "bh_voltarget":
            # Moreira & Muir (2017) volatility-managed long position, 10 % target.
            vol = max(float(row["realized_vol_21d"]), 0.05)
            pos = min(1.0, 0.10 / vol)
        elif name == "carry_rule":
            # Term-structure carry (Koijen et al. 2018): long in backwardation,
            # short in contango, 10 % volatility target (63-day realised vol).
            vol = max(float(row["realized_vol_63d"]), 0.05)
            pos = float(np.sign(row["carry_1_2"])) * min(1.0, 0.10 / vol)
        else:
            raise ValueError(name)
        return np.array([pos], dtype=np.float32)
    return act


# ─────────────────────────────────────────────────────────────────────────────
# Standard PPO (NB09 setup)
# ─────────────────────────────────────────────────────────────────────────────

STD_PPO_HPARAMS = dict(
    learning_rate=1.1248613366724763e-05, n_steps=256, batch_size=64, n_epochs=12,
    gamma=0.9662147292485339, gae_lambda=0.9589030964252582, clip_range=0.2,
    ent_coef=0.005, vf_coef=0.5, max_grad_norm=0.9972118925528495,
)


def _train_std_ppo(base_train, timesteps: int, seed: int):
    from stable_baselines3 import PPO
    model = PPO("MlpPolicy", base_train, seed=seed, device="cpu", verbose=0, **STD_PPO_HPARAMS)
    model.learn(total_timesteps=timesteps, progress_bar=False)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# v3 hybrid (NB08 setup, leak-fixed)
# ─────────────────────────────────────────────────────────────────────────────

V3_CONFIG: Dict[str, Any] = dict(
    forecaster_lookback=60, forecaster_epochs=5,
    hmm_states=3, hmm_vol_window=20, hmm_seed=42,
    ppo_lr=3e-4, ppo_hidden=64, kelly_frac=0.5, gamma=0.97, gae_lambda=0.95,
    clip=0.2, ent_coef=0.01,
    target_vol=0.05, vol_scaler_min=0.3, vol_scaler_max=1.5, garch_idx=4,
    ood_alpha=0.8, ood_percentile=75, ewma_window=60, autocorr_window=20,
    chop_slope=2.0, chop_intercept=0.7,
    crisis_cap=0.0, volatile_cap=0.2, trend_cap=0.5,
    consensus_danger=True, consensus_alpha=0.6, dir_window=20,
    rolling_vol_window=20,
    primary_regime={"lstm": "trend", "transformer": "trend",
                    "xgboost": "volatile", "cnn": "volatile", "garch": "trend"},
)


def build_v3_envs(base_train, base_test, features, cfg=V3_CONFIG,
                  train_forecasts: str = "in_sample", device: str = "cpu"):
    """Fit forecasters / HMM / ensemble and wrap both envs.  Returns
    (hybrid_train, hybrid_test, regime_info, ensemble, diagnostics)."""
    from src.regime_hmm import RegimeHMM
    from src.forecasters import build_default_forecasters
    from src.ensemble import RegimeAwareEnsemble, stack_forecaster_predictions, classify_regimes
    from src.constraint_ppo import HybridForecastEnv, compute_p10_train

    if train_forecasts != "in_sample":
        raise NotImplementedError(train_forecasts)   # Phase 3: out-of-fold

    tr_df = base_train.df
    te_df = base_test.df
    hist = tr_df.iloc[:-(base_test.lookback + 1)]

    with _Quiet(io.StringIO()):
        hmm = RegimeHMM(n_states=cfg["hmm_states"], vol_window=cfg["hmm_vol_window"],
                        random_state=cfg["hmm_seed"]).fit(tr_df)
    train_rp = hmm.predict_proba(tr_df)
    test_rp = hmm.predict_proba(te_df, context=hist)
    regime_info = classify_regimes(hmm, trend_cap=cfg["trend_cap"],
                                   volatile_cap=cfg["volatile_cap"], crisis_cap=cfg["crisis_cap"])

    forecasters = build_default_forecasters(features, lookback=cfg["forecaster_lookback"],
                                            epochs=cfg["forecaster_epochs"], device=device)
    with _Quiet(io.StringIO()):
        for fc in forecasters:
            lbl = cfg["primary_regime"].get(fc.name, "trend")
            pri = next((k for k, l in enumerate(regime_info["labels"]) if l == lbl), 0)
            fc.fit(tr_df, sample_weights=train_rp[:, pri] + 0.3)

    train_mus, train_sigs = stack_forecaster_predictions(forecasters, tr_df)
    test_mus, test_sigs = stack_forecaster_predictions(forecasters, te_df, context=hist)

    target = np.roll(tr_df["log_return"].fillna(0).values, -1).astype(np.float64)
    target[-1] = np.nan
    ens = RegimeAwareEnsemble(n_regimes=cfg["hmm_states"], n_forecasters=len(forecasters)
                              ).fit(train_mus, train_rp, target)

    common = dict(
        sigma_garch_idx=cfg["garch_idx"],
        sigma_train_floor=float(tr_df["log_return"].std()),
        target_vol=cfg["target_vol"], vol_scaler_min=cfg["vol_scaler_min"],
        vol_scaler_max=cfg["vol_scaler_max"],
        use_ood_attenuation=True,
        ood_p90=float(np.percentile(train_mus.std(axis=1), cfg["ood_percentile"])),
        ood_attenuation_alpha=cfg["ood_alpha"],
        use_ewma_corr=True, ewma_window=cfg["ewma_window"],
        use_autocorr_feature=True, autocorr_window=cfg["autocorr_window"],
        use_disagreement_in_sigma=True, use_rolling_vol_in_sigma=True,
        rolling_vol_window=cfg["rolling_vol_window"],
        use_chop_attenuation=True, chop_slope=cfg["chop_slope"], chop_intercept=cfg["chop_intercept"],
        use_consensus_danger=cfg["consensus_danger"],
        p10_train=compute_p10_train(train_mus) if cfg["consensus_danger"] else 0.0,
        dir_history_window=cfg["dir_window"], consensus_danger_alpha=cfg["consensus_alpha"],
    )
    h_train = HybridForecastEnv(base_train, train_mus, train_sigs, train_rp, ens, **common)
    h_test = HybridForecastEnv(base_test, test_mus, test_sigs, test_rp, ens, **common)

    # Diagnostic: forecast skill on train vs test (the "forecast-skill gap")
    # Pairs (μ̂ at close of row d, return of row d+1).  The test frame starts
    # with `lookback` rows borrowed from the train window, so the test score
    # starts at row `lookback` — only decisions actually traded out of sample.
    # Pearson is dominated by a few fat-tail days on WTI, so the rank IC
    # (Spearman) and directional hit rate are reported alongside it.
    from scipy.stats import spearmanr

    def _skill(mus, df, rp, start):
        mu = ens.predict(mus, np.ones_like(mus) * 0.02, rp)[start:-1, 0]
        y = df["log_return"].values[start + 1:]
        ok = np.isfinite(mu) & np.isfinite(y) & (mu != 0)
        if ok.sum() <= 10:
            return float("nan"), float("nan"), float("nan")
        m, t = mu[ok], y[ok]
        nz = t != 0
        return (float(np.corrcoef(m, t)[0, 1]), float(spearmanr(m, t)[0]),
                float(np.mean(np.sign(m[nz]) == np.sign(t[nz]))))
    tr_p, tr_s, tr_h = _skill(train_mus, tr_df, train_rp, 0)
    te_p, te_s, te_h = _skill(test_mus, te_df, test_rp, base_test.lookback)
    diag = {"ens_corr_train": tr_p, "ens_corr_test": te_p,
            "ens_ic_train": tr_s, "ens_ic_test": te_s,
            "ens_hit_train": tr_h, "ens_hit_test": te_h,
            "regime_labels": regime_info["labels"],
            "ens_weights": ens.regime_weight_matrix().mean(axis=0).round(4).tolist()}
    return h_train, h_test, regime_info, ens, diag


def _regime_obs_offset(cfg) -> int:
    """Index of the first regime probability in the HybridForecastEnv obs:
    [μ, σ_eff, μ/σ, ood, corr, autocorr, (groupthink, dir_acc), regime…]."""
    return 3 + 3 + (2 if cfg["consensus_danger"] else 0)


def _train_v3_ppo(h_train, regime_info, cfg, timesteps: int, seed: int):
    from src.constraint_ppo import make_compact_ppo
    model = make_compact_ppo(
        h_train, learning_rate=cfg["ppo_lr"], hidden=cfg["ppo_hidden"],
        kelly_fraction=cfg["kelly_frac"], kelly_per_regime=regime_info["kelly_caps"],
        n_regimes=cfg["hmm_states"], regime_obs_offset=_regime_obs_offset(cfg), detach_kelly=True,
        gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"], clip_range=cfg["clip"],
        ent_coef=cfg["ent_coef"], seed=seed, device="cpu", verbose=0,
    )
    model.learn(total_timesteps=timesteps, progress_bar=False)
    return model


def kelly_rule_policy(regime_info, cfg=V3_CONFIG) -> Callable:
    """Closed-form counterpart of ConstraintAwareActionNet: direction = sign(μ),
    magnitude = 1, so action = sign(μ) · clamp(Σ_r p_r cap_r · |μ/σ²|, 0, 1).
    The env then applies the same vol-target / OOD / chop / consensus layers."""
    off, R = _regime_obs_offset(cfg), cfg["hmm_states"]
    caps = np.asarray(regime_info["kelly_caps"], dtype=np.float64)

    def act(obs):
        mu, sig = float(obs[0]), max(float(obs[1]), 1e-6)
        p = np.asarray(obs[off:off + R], dtype=np.float64)
        frac = float(p @ caps / (p.sum() + 1e-8))
        k = min(max(frac * abs(mu / sig ** 2), 0.0), 1.0)
        return np.array([np.sign(mu) * k], dtype=np.float32)
    return act


# ─────────────────────────────────────────────────────────────────────────────
# Job entry point
# ─────────────────────────────────────────────────────────────────────────────

AGENTS = ("buy_hold", "momentum", "vol_momentum", "std_ppo", "v3_naive", "kelly_rule",
          "oof_ppo", "skill_ppo", "skill_sac")
LEARNED = ("std_ppo", "v3_naive", "oof_ppo", "skill_ppo", "skill_sac")

# SAC does one gradient step per env step (PPO: ~12 per 256), so it is far
# slower per step and far more sample-efficient; it gets a fixed budget.
SAC_TIMESTEPS = 120_000
SAC_HPARAMS = dict(learning_rate=3e-4, buffer_size=200_000, batch_size=256, tau=0.005,
                   gamma=0.97, train_freq=1, gradient_steps=1, learning_starts=5_000,
                   ent_coef="auto", policy_kwargs=dict(net_arch=[64, 64]))


def _train_sac(env, timesteps: int, seed: int):
    from stable_baselines3 import SAC
    model = SAC("MlpPolicy", env, seed=seed, device="cpu", verbose=0, **SAC_HPARAMS)
    model.learn(total_timesteps=timesteps, progress_bar=False)
    return model


def run_job(agent: str, split_idx: int, seed: int, project_root: str,
            timestep_scale: float = 1.0, device: str = "cpu",
            cache_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Train + evaluate one (agent, split, seed).  Returns None if split skipped."""
    import yaml, os
    from src.data import load_dataset

    th.set_num_threads(1)
    _seed_everything(seed)
    df, features, splits = load_dataset(project_root)
    with open(os.path.join(project_root, "configs", "best_env_config.yaml")) as f:
        env_cfg = yaml.safe_load(f)

    factory = WalkForwardEnvFactory(df, features, splits, env_cfg)
    with _Quiet(io.StringIO()):
        base_train, base_test, _ = factory.get_split(split_idx)
    if base_train is None or len(base_train.df) < MIN_TRAIN_DAYS:
        return None

    sp = splits[split_idx]
    train_days = len(base_train.df)
    ts = timesteps_for(train_days, timestep_scale)
    rec: Dict[str, Any] = {
        "agent": agent, "split": split_idx + 1, "seed": seed,
        "train_start": str(sp["train_start"].date()), "test_start": str(sp["test_start"].date()),
        "test_end": str(sp["test_end"].date()), "train_days": train_days,
        "timesteps": 0,
    }
    t0 = time.time()

    if agent in RULES:
        log = rollout(base_test, base_test, _rule_policy(agent, base_test))
    elif agent == "std_ppo":
        model = _train_std_ppo(base_train, ts, seed)
        log = rollout(base_test, base_test,
                      lambda o: model.predict(o, deterministic=True)[0])
    elif agent == "v3_naive":
        h_train, h_test, rinfo, _, diag = build_v3_envs(base_train, base_test, features, device=device)
        rec["diagnostics"] = diag
        model = _train_v3_ppo(h_train, rinfo, V3_CONFIG, ts, seed)
        log = rollout(h_test, base_test, lambda o: model.predict(o, deterministic=True)[0])
    elif agent == "kelly_rule":
        # Seed only affects the forecasters (no policy is trained).
        _, h_test, rinfo, _, diag = build_v3_envs(base_train, base_test, features, device=device)
        rec["diagnostics"] = diag
        log = rollout(h_test, base_test, kelly_rule_policy(rinfo))
    elif agent in ("oof_ppo", "skill_ppo", "skill_sac"):
        from src.skill import build_skill_envs
        h_train, h_test, rinfo, diag = build_skill_envs(
            base_train, base_test, features, V3_CONFIG, randomise=(agent != "oof_ppo"),
            seed=seed, cache_dir=cache_dir or os.path.join(project_root, "results", "cache", "oof"),
            cache_key=f"split{split_idx + 1:02d}_seed{seed}", device=device)
        rec["diagnostics"] = diag
        if agent == "skill_sac":
            ts = max(int(SAC_TIMESTEPS * timestep_scale), 2_048)
            model = _train_sac(h_train, ts, seed)
        else:
            model = _train_v3_ppo(h_train, rinfo, V3_CONFIG, ts, seed)
        log = rollout(h_test, base_test, lambda o: model.predict(o, deterministic=True)[0])
    else:
        raise ValueError(f"unknown agent {agent!r}")
    if agent in LEARNED:
        rec["timesteps"] = ts

    rec["seconds"] = round(time.time() - t0, 1)
    return _finish(rec, log, sp["test_start"])
