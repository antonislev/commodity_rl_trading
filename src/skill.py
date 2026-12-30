"""
Phase 3 — skill-calibrated training (the thesis contribution).

Problem (the "forecast-skill gap", measured in Phase 2)
-------------------------------------------------------
v3 trains its PPO agent on forecasts the forecasters produced for the very
days they were fitted on.  In-sample the ensemble looks skilful (rank IC 0.26,
58 % direction hit rate); out of sample the skill vanishes (IC 0.003, 50.2 %).
The agent therefore learns to trust a signal that is far better in training
than it will ever be at test time, and v3 ends up no better than mechanically
following the forecasts (forecast-Kelly rule, p = 0.88).

Remedy — three ingredients
--------------------------
1. Out-of-fold (OOF) forecasts.  The training window is cut into a burn-in
   block followed by ``n_folds`` contiguous blocks.  Block k is forecast by
   forecasters fitted only on the rows before it (expanding window), so every
   training-time forecast is a genuine out-of-sample forecast.  The ensemble
   weights, the OOD / consensus thresholds and the PPO agent all learn from
   these honest forecasts; the agent is trained on the OOF rows only.

2. A causal skill feature.  The agent observes how good the ensemble has been
   *recently*: the rolling direction hit rate and the rolling correlation of
   (μ̂_{s}, r_{s+1}) over the last W days, both using only returns already
   realised.  Unlike v3's in-episode EWMA, this is computed over the whole
   series, so it is warm on the first test day instead of starting from zero.

3. Forecast-skill randomisation (cf. domain randomisation in robotics).  Each
   training episode the forecasts are a blend
       μ_ep = s · μ_in-sample + (1 − s) · μ_OOF,   s ~ 0 w.p. p0, else U(0, 1)
   so the agent experiences the full range from "forecasts are useless" to
   "forecasts look excellent", and the skill feature tells it which one it is
   in.  It must therefore learn *conditional* trust — size up only when the
   forecasts have recently been right — instead of a fixed trust level that
   is calibrated to in-sample skill.

Agents built from this module (see src/pipelines.py)
----------------------------------------------------
  oof_ppo    1 + 2           (ablation: honest forecasts, no randomisation)
  skill_ppo  1 + 2 + 3       (proposed, constraint-PPO as in v3)
  skill_sac  1 + 2 + 3       (proposed, SAC with a plain MLP policy)
"""

from __future__ import annotations

import io
import os
import tempfile
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.constraint_ppo import HybridForecastEnv

SKILL_WINDOW = 60
N_SKILL_FEATURES = 2


# ─────────────────────────────────────────────────────────────────────────────
# 1. Out-of-fold forecasts
# ─────────────────────────────────────────────────────────────────────────────

def oof_boundaries(n_rows: int, n_folds: int = 4, burn_frac: float = 0.4,
                   min_burn: int = 378) -> list:
    """Start rows of the burn-in-free blocks: [b_0, b_1, …, b_folds = n_rows]."""
    burn = int(min(max(min_burn, burn_frac * n_rows), n_rows - 2 * SKILL_WINDOW))
    return [int(round(x)) for x in np.linspace(burn, n_rows, n_folds + 1)]


def fit_predict_oof(tr_df: pd.DataFrame, features, train_rp: np.ndarray,
                    regime_info: Dict[str, Any], cfg: Dict[str, Any],
                    n_folds: int = 4, device: str = "cpu"):
    """
    Expanding-window OOF forecasts on the training window.

    Returns (oof_mus, oof_sigs, oof_start): arrays of len(tr_df) whose rows
    before ``oof_start`` are NaN (burn-in, never used for training).

    Causality: the forecaster for block [b_k, b_{k+1}) is fitted on rows
    < b_k; a sequence target y_i = r_{i+lookback} only reaches row b_k − 1,
    i.e. returns realised before the first forecast of the block.  The
    forecast for row t uses features up to row t and predicts r_{t+1}.
    """
    from src.forecasters import build_default_forecasters
    from src.ensemble import stack_forecaster_predictions
    from src.pipelines import _Quiet

    n = len(tr_df)
    bounds = oof_boundaries(n, n_folds)
    K = 5
    mus = np.full((n, K), np.nan, dtype=np.float32)
    sigs = np.full((n, K), np.nan, dtype=np.float32)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        fit_df = tr_df.iloc[:lo]
        fcs = build_default_forecasters(features, lookback=cfg["forecaster_lookback"],
                                        epochs=cfg["forecaster_epochs"], device=device)
        with _Quiet(io.StringIO()):
            for fc in fcs:
                lbl = cfg["primary_regime"].get(fc.name, "trend")
                pri = next((k for k, l in enumerate(regime_info["labels"]) if l == lbl), 0)
                fc.fit(fit_df, sample_weights=train_rp[:lo, pri] + 0.3)
        m, s = stack_forecaster_predictions(fcs, tr_df.iloc[lo:hi], context=fit_df)
        mus[lo:hi], sigs[lo:hi] = m, s
    return mus, sigs, bounds[0]


def _atomic_savez(path: str, **arrays) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".npz")
    os.close(fd)
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Causal skill features
# ─────────────────────────────────────────────────────────────────────────────

def skill_features(mu: np.ndarray, log_ret: np.ndarray, window: int = SKILL_WINDOW,
                   ret_clip: Optional[float] = None, min_obs: int = 20) -> np.ndarray:
    """
    (T, 2) causal skill features for row t, using pairs (μ_s, r_{s+1}) with
    s + 1 ≤ t, i.e. only returns realised by the close of row t:

      [:, 0]  2 · hit_rate − 1   ∈ [−1, 1]   (0 = coin flip)
      [:, 1]  Pearson corr       ∈ [−1, 1]   returns winsorised at ±ret_clip

    Rows with fewer than ``min_obs`` valid pairs get 0 (uninformative).
    """
    mu = np.asarray(mu, dtype=np.float64)
    r = np.asarray(log_ret, dtype=np.float64)
    T = len(mu)
    if ret_clip is not None:
        r = np.clip(r, -ret_clip, ret_clip)
    # pair p_s = (mu_s, r_{s+1}), realised at row s+1
    pm = np.full(T, np.nan); pr = np.full(T, np.nan)
    pm[1:], pr[1:] = mu[:-1], r[1:]                 # index = realisation row
    ok = np.isfinite(pm) & np.isfinite(pr) & (pm != 0) & (pr != 0)
    s = pd.DataFrame({
        "hit": np.where(ok, (np.sign(pm) == np.sign(pr)).astype(float), np.nan),
        "m": np.where(ok, pm, np.nan), "r": np.where(ok, pr, np.nan),
    })
    roll = s.rolling(window, min_periods=min_obs)
    hit = roll["hit"].mean().values
    corr = roll["m"].corr(s["r"]).values
    out = np.zeros((T, 2), dtype=np.float32)
    out[:, 0] = np.nan_to_num(2.0 * hit - 1.0)
    out[:, 1] = np.nan_to_num(np.clip(corr, -1.0, 1.0))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 3. Environment: skill features + forecast-skill randomisation
# ─────────────────────────────────────────────────────────────────────────────

class SkillAwareEnv(HybridForecastEnv):
    """
    HybridForecastEnv whose observation is extended (at the end, so every
    existing index — μ, σ, regime offset — is unchanged) by the two causal
    skill features of the *ensemble* forecast.

    If ``mus_in_sample`` is given, every reset draws a skill level s and the
    per-forecaster μ become s · μ_IS + (1 − s) · μ_OOF (forecast-skill
    randomisation).  The ensemble forecast, the forecast-dependent memo and
    the skill features are recomputed for that episode.
    """

    def __init__(self, base_env, forecast_mus, forecast_sigmas, regime_probs, ensemble,
                 mus_in_sample: Optional[np.ndarray] = None, p_zero: float = 0.5,
                 skill_window: int = SKILL_WINDOW, ret_clip: Optional[float] = None,
                 rng_seed: int = 0, **kw):
        super().__init__(base_env, forecast_mus, forecast_sigmas, regime_probs, ensemble, **kw)
        from gymnasium import spaces
        self._mus_oof = self.forecast_mus.copy()
        self._mus_is = None if mus_in_sample is None else mus_in_sample.astype(np.float32)
        self.p_zero = float(p_zero)
        self.skill_window = int(skill_window)
        self.ret_clip = ret_clip
        self._rng = np.random.default_rng(rng_seed)
        self.skill_level = 0.0
        self._skill = self._compute_skill()
        self._obs_dim += N_SKILL_FEATURES
        self.observation_space = spaces.Box(low=-10.0, high=10.0,
                                            shape=(self._obs_dim,), dtype=np.float32)

    def _compute_skill(self) -> np.ndarray:
        return skill_features(self._ensemble_pred[:, 0], self.base_env.return_arr,
                              self.skill_window, self.ret_clip)

    def _set_skill_level(self, s: float) -> None:
        self.skill_level = float(s)
        mus = self._mus_oof if s == 0.0 else s * self._mus_is + (1.0 - s) * self._mus_oof
        self.forecast_mus = mus.astype(np.float32)
        self._ensemble_pred = self.ensemble.predict(self.forecast_mus, self.forecast_sigmas,
                                                    self.regime_probs)
        self._memo = {k: v for k, v in self._memo.items() if k[0] in ("ac", "vol")}
        self._skill = self._compute_skill()

    def reset(self, seed=None, options=None):
        if self._mus_is is not None:
            s = 0.0 if self._rng.random() < self.p_zero else float(self._rng.random())
            self._set_skill_level(s)
        return super().reset(seed=seed, options=options)

    def _compact_obs(self) -> np.ndarray:
        obs = super()._compact_obs()
        env = self.base_env
        idx = min(env.start_idx + env.lookback + env.current_step, len(self._skill) - 1)
        return np.concatenate([obs, self._skill[idx]]).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Build train / test envs for the Phase 3 agents
# ─────────────────────────────────────────────────────────────────────────────

def build_skill_envs(base_train, base_test, features, cfg, randomise: bool,
                     seed: int, cache_dir: Optional[str] = None, cache_key: str = "",
                     device: str = "cpu", n_folds: int = 4, p_zero: float = 0.5):
    """
    Returns (h_train, h_test, regime_info, diagnostics).

    h_train runs on the OOF rows of the training window only; h_test on the
    usual test frame.  Forecaster fits (full-train + OOF folds) are cached per
    (split, seed) so the three Phase 3 agents share identical forecasts.
    """
    from src.regime_hmm import RegimeHMM
    from src.forecasters import build_default_forecasters
    from src.ensemble import RegimeAwareEnsemble, stack_forecaster_predictions, classify_regimes
    from src.constraint_ppo import compute_p10_train
    from src.environment import CommodityTradingEnv
    from src.pipelines import _Quiet

    tr_df, te_df = base_train.df, base_test.df
    n_hist = base_test.lookback + 1
    hist = tr_df.iloc[:-n_hist]

    with _Quiet(io.StringIO()):
        hmm = RegimeHMM(n_states=cfg["hmm_states"], vol_window=cfg["hmm_vol_window"],
                        random_state=cfg["hmm_seed"]).fit(tr_df)
    train_rp = hmm.predict_proba(tr_df)
    test_rp = hmm.predict_proba(te_df, context=hist)
    regime_info = classify_regimes(hmm, trend_cap=cfg["trend_cap"],
                                   volatile_cap=cfg["volatile_cap"], crisis_cap=cfg["crisis_cap"])

    path = os.path.join(cache_dir, f"{cache_key}.npz") if cache_dir else None
    if path and os.path.exists(path):
        z = np.load(path)
        is_mus, is_sigs, te_mus, te_sigs = z["is_mus"], z["is_sigs"], z["te_mus"], z["te_sigs"]
        oof_mus, oof_sigs, oof_start = z["oof_mus"], z["oof_sigs"], int(z["oof_start"])
    else:
        fcs = build_default_forecasters(features, lookback=cfg["forecaster_lookback"],
                                        epochs=cfg["forecaster_epochs"], device=device)
        with _Quiet(io.StringIO()):
            for fc in fcs:
                lbl = cfg["primary_regime"].get(fc.name, "trend")
                pri = next((k for k, l in enumerate(regime_info["labels"]) if l == lbl), 0)
                fc.fit(tr_df, sample_weights=train_rp[:, pri] + 0.3)
        is_mus, is_sigs = stack_forecaster_predictions(fcs, tr_df)
        te_mus, te_sigs = stack_forecaster_predictions(fcs, te_df, context=hist)
        oof_mus, oof_sigs, oof_start = fit_predict_oof(tr_df, features, train_rp, regime_info,
                                                       cfg, n_folds=n_folds, device=device)
        if path:
            _atomic_savez(path, is_mus=is_mus, is_sigs=is_sigs, te_mus=te_mus, te_sigs=te_sigs,
                          oof_mus=oof_mus, oof_sigs=oof_sigs, oof_start=oof_start)

    # The test frame's first n_hist rows are the last training rows: give them
    # their OOF forecasts, so the skill feature at the first test day reflects
    # honest forecasts rather than in-sample ones.
    te_mus, te_sigs = te_mus.copy(), te_sigs.copy()
    te_mus[:n_hist], te_sigs[:n_hist] = oof_mus[-n_hist:], oof_sigs[-n_hist:]

    sl = slice(oof_start, None)
    o_mus, o_sigs, o_rp = oof_mus[sl], oof_sigs[sl], train_rp[sl]
    target = np.roll(tr_df["log_return"].fillna(0).values, -1).astype(np.float64)[sl]
    target[-1] = np.nan
    ens = RegimeAwareEnsemble(n_regimes=cfg["hmm_states"], n_forecasters=o_mus.shape[1]
                              ).fit(o_mus, o_rp, target)

    sub = tr_df.iloc[oof_start:]
    tcfg = dict(base_train.config)
    tcfg["episode_length"] = min(tcfg["episode_length"], len(sub) - tcfg["lookback_window"])
    with _Quiet(io.StringIO()):
        sub_env = CommodityTradingEnv(sub, base_train.features, tcfg, "train", base_train.scaler)

    ret_clip = 3.0 * float(tr_df["log_return"].std())
    common = dict(
        sigma_garch_idx=cfg["garch_idx"],
        sigma_train_floor=float(tr_df["log_return"].std()),
        target_vol=cfg["target_vol"], vol_scaler_min=cfg["vol_scaler_min"],
        vol_scaler_max=cfg["vol_scaler_max"],
        use_ood_attenuation=True,
        ood_p90=float(np.percentile(o_mus.std(axis=1), cfg["ood_percentile"])),
        ood_attenuation_alpha=cfg["ood_alpha"],
        use_ewma_corr=True, ewma_window=cfg["ewma_window"],
        use_autocorr_feature=True, autocorr_window=cfg["autocorr_window"],
        use_disagreement_in_sigma=True, use_rolling_vol_in_sigma=True,
        rolling_vol_window=cfg["rolling_vol_window"],
        use_chop_attenuation=True, chop_slope=cfg["chop_slope"], chop_intercept=cfg["chop_intercept"],
        use_consensus_danger=cfg["consensus_danger"],
        p10_train=compute_p10_train(o_mus) if cfg["consensus_danger"] else 0.0,
        dir_history_window=cfg["dir_window"], consensus_danger_alpha=cfg["consensus_alpha"],
        ret_clip=ret_clip,
    )
    h_train = SkillAwareEnv(sub_env, o_mus, o_sigs, o_rp, ens,
                            mus_in_sample=is_mus[sl] if randomise else None,
                            p_zero=p_zero, rng_seed=seed, **common)
    h_test = SkillAwareEnv(base_test, te_mus, te_sigs, test_rp, ens, **common)

    diag = {"oof_start": int(oof_start), "oof_rows": int(len(sub)),
            "regime_labels": regime_info["labels"],
            "ens_weights": ens.regime_weight_matrix().mean(axis=0).round(4).tolist()}
    diag.update(_skill_diag("oof", ens, o_mus, o_sigs, o_rp, sub["log_return"].values, 0))
    diag.update(_skill_diag("is", ens, is_mus[sl], is_sigs[sl], o_rp, sub["log_return"].values, 0))
    diag.update(_skill_diag("test", ens, te_mus, te_sigs, test_rp, te_df["log_return"].values,
                            base_test.lookback))
    return h_train, h_test, regime_info, diag


def _skill_diag(tag, ens, mus, sigs, rp, log_ret, start) -> Dict[str, float]:
    from scipy.stats import spearmanr
    mu = ens.predict(mus, sigs, rp)[start:-1, 0]
    y = np.asarray(log_ret, dtype=np.float64)[start + 1:]
    ok = np.isfinite(mu) & np.isfinite(y) & (mu != 0) & (y != 0)
    if ok.sum() <= 10:
        return {f"ens_ic_{tag}": float("nan"), f"ens_hit_{tag}": float("nan")}
    return {f"ens_ic_{tag}": float(spearmanr(mu[ok], y[ok])[0]),
            f"ens_hit_{tag}": float(np.mean(np.sign(mu[ok]) == np.sign(y[ok])))}
