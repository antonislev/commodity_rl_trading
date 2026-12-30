"""
Look-ahead (causality) tests for the final pipeline.

Core idea: perturb every observation *after* time t and check that nothing
the agent sees at time t changes.  Run with:

    python -m pytest tests -q
"""

import io
import contextlib
import os
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data import load_dataset                      # noqa: E402
from src.environment import WalkForwardEnvFactory      # noqa: E402
from src.regime_hmm import RegimeHMM                   # noqa: E402

SPLIT = 15  # 0-based, mid-sample


@pytest.fixture(scope="module")
def data():
    df, features, splits = load_dataset(ROOT)
    with open(os.path.join(ROOT, "configs", "best_env_config.yaml")) as f:
        cfg = yaml.safe_load(f)
    return df, features, splits, cfg


def _perturb_after(df, t, cols=None):
    out = df.copy()
    cols = cols or ["log_return", "close"]
    rng = np.random.default_rng(0)
    for c in cols:
        vals = out[c].values.copy()
        sd = 3.0 * (np.nanstd(vals) + 1e-3)
        vals[t + 1:] = vals[t + 1:] + rng.normal(0, sd, len(vals) - t - 1)
        out[c] = vals
    return out


def test_april_2020_returns_not_fabricated(data):
    df = data[0]
    assert df.loc["2020-04-20", "log_return"] == 0.0
    # The move across the negative print is booked on the next positive settle
    assert df.loc["2020-04-21", "log_return"] == pytest.approx(np.log(10.01 / 18.27), abs=1e-4)
    assert np.isfinite(df["log_return"]).all()
    # Away from the event and the roll days, returns equal log price changes
    calc = np.log(df["close"] / df["close"].shift(1))
    ok = (df["close"] > 0) & (df["close"].shift(1) > 0) & (df["is_roll"] == 0)
    np.testing.assert_allclose(df.loc[ok, "log_return"].iloc[1:], calc[ok].iloc[1:], atol=1e-4)


def test_roll_adjustment(data):
    """Roll days follow the CL expiry calendar (~12 a year); on them the return
    is the investable F1_t / F2_{t-1}; every other day is untouched."""
    from src.data import load_eia_curve
    df = data[0]
    raw, _, _ = load_dataset(ROOT, roll_adjust=False)
    raw = raw.loc[df.index]
    years = (df.index[-1] - df.index[0]).days / 365.25
    assert 11.5 < df["is_roll"].sum() / years < 12.5
    changed = ~np.isclose(df["log_return"], raw["log_return"], atol=1e-12)
    assert (df.loc[changed, "is_roll"] == 1).all()
    f = load_eia_curve(ROOT).reindex(df.index)
    roll = (df["is_roll"] == 1) & f["F2"].shift(1).notna() & (df["close"] > 0)
    inv = np.log(df["close"] / f["F2"].shift(1))[roll]
    assert np.median(np.abs(df.loc[roll, "log_return"] - inv)) < 2e-3
    # roll-day returns look like ordinary days once the gap is removed
    r = df["log_return"].abs()
    assert r[df.is_roll == 1].median() < 1.15 * r[df.is_roll == 0].median()


def test_roll_cost_charged_on_roll_days_only(data):
    df, features, splits, cfg = data
    fac = WalkForwardEnvFactory(df, features, splits, cfg)
    _, env, _ = fac.get_split(SPLIT)
    env.reset(seed=0)
    env.step(np.array([1.0], dtype=np.float32)); env.step(np.array([1.0], dtype=np.float32))
    for _ in range(80):
        d = env.start_idx + env.lookback + env.current_step
        v0 = env.portfolio_value
        env.step(np.array([1.0], dtype=np.float32))     # no trading: position stays 1
        implied_cost = env.pnl_arr[d] - (env.portfolio_value / v0 - 1)
        expect = cfg["roll_cost"] if env.roll_arr[d] else 0.0
        assert implied_cost == pytest.approx(expect, abs=1e-6)


def test_curve_features_are_causal(data):
    from src.data import add_curve_features, load_eia_curve
    df = data[0]
    curve = load_eia_curve(ROOT)
    t = df.index[2500]
    a = add_curve_features(df.copy(), curve)
    bumped = curve.copy()
    bumped.loc[bumped.index > t] *= 1.5 + np.random.default_rng(0).random((int((bumped.index > t).sum()), 4))
    b = add_curve_features(df.copy(), bumped)
    cols = ["carry_1_2", "slope_1_4", "carry_chg_21d", "regime_curve", "roll_period"]
    pd.testing.assert_frame_equal(a.loc[:t, cols], b.loc[:t, cols])
    assert not a.loc[t:, "carry_1_2"].iloc[1:].equals(b.loc[t:, "carry_1_2"].iloc[1:])


@pytest.mark.parametrize("split", [2, SPLIT])
def test_hmm_filtered_is_causal(data, split):
    df, _, splits, _ = data
    sp = splits[split]
    tr = df[(df.index >= sp["train_start"]) & (df.index < sp["train_end"])]
    te = df[(df.index >= sp["test_start"]) & (df.index < sp["test_end"])]
    with contextlib.redirect_stdout(io.StringIO()):
        hmm = RegimeHMM(n_states=3, random_state=42).fit(tr)
    t = 40
    pert = _perturb_after(te, t, ["log_return"])
    f0 = hmm.predict_proba(te, context=tr)
    f1 = hmm.predict_proba(pert, context=tr)
    np.testing.assert_allclose(f0[: t + 1], f1[: t + 1], atol=1e-6)


def test_every_test_day_is_traded(data):
    df, features, splits, cfg = data
    from src.pipelines import rollout
    fac = WalkForwardEnvFactory(df, features, splits, cfg)
    _, test_env, _ = fac.get_split(SPLIT)
    log = rollout(test_env, test_env, lambda o: np.array([1.0], dtype=np.float32))
    sp = splits[SPLIT]
    test_days = df[(df.index >= sp["test_start"]) & (df.index < sp["test_end"])].index
    logged = log[log.index >= sp["test_start"]]
    assert list(logged.index) == list(test_days)
    # Position ramps 0 -> 0.5 -> 1.0 (position_change_limit = 0.5), so the
    # first test day is already held at 0.5 and every later day at 1.0.
    assert logged["position_held"].iloc[0] == pytest.approx(0.5)
    np.testing.assert_allclose(logged["position_held"].values[1:], 1.0)
    # P&L uses simple returns (w * r_simple), not log returns
    np.testing.assert_allclose(logged["market_ret"].values,
                               df.loc[test_days, "simple_return"].values, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(logged["market_ret"].values,
                               np.expm1(df.loc[test_days, "log_return"].values), rtol=1e-4, atol=1e-6)


def test_no_holiday_rows_and_clean_momentum(data):
    df = data[0]
    fake = (df["volume"] == 0) & (df["log_return"] == 0) & (df["close"] == df["close"].shift(1))
    assert not fake.any()
    assert df.attrs["dropped_holidays"] > 150
    assert len(df) / ((df.index[-1] - df.index[0]).days / 365.25) < 254
    # momentum around the negative settle is computed from positive closes only
    assert df.loc["2020-05-19", "momentum_1m"] > 0


def test_env_observation_excludes_future_rows(data):
    df, features, splits, cfg = data
    fac = WalkForwardEnvFactory(df, features, splits, cfg)
    _, env, _ = fac.get_split(SPLIT)
    env.reset(seed=0)
    for _ in range(10):
        env.step(np.array([0.5], dtype=np.float32))
    d = env.start_idx + env.lookback + env.current_step
    obs0 = env._get_observation()
    env.features_arr[d + 1:] += 100.0               # corrupt the future
    obs1 = env._get_observation()
    np.testing.assert_array_equal(obs0, obs1)
    env.features_arr[d] += 1.0                      # row d itself IS known
    assert not np.array_equal(obs0, env._get_observation())


@pytest.mark.slow
def test_forecasts_are_causal(data):
    """Prediction at row t (which forecasts ret[t+1]) ignores rows > t."""
    df, features, splits, _ = data
    from src.forecasters import build_default_forecasters
    from src.ensemble import stack_forecaster_predictions
    sp = splits[SPLIT]
    tr = df[(df.index >= sp["train_start"]) & (df.index < sp["train_end"])].iloc[-600:]
    te = df[(df.index >= sp["test_start"]) & (df.index < sp["test_end"])]
    fcs = build_default_forecasters(features, lookback=60, epochs=1, device="cpu")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        for fc in fcs:
            fc.fit(tr)
    t = 50
    pert = _perturb_after(te, t, ["log_return"] + list(features))
    m0, s0 = stack_forecaster_predictions(fcs, te, context=tr)
    m1, s1 = stack_forecaster_predictions(fcs, pert, context=tr)
    np.testing.assert_allclose(m0[: t + 1], m1[: t + 1], atol=1e-6)
    np.testing.assert_allclose(s0[: t + 1], s1[: t + 1], atol=1e-6)


def test_calendar_features_ignore_unannounced_meetings(data):
    df = data[0]
    # 2020-03-02: the 3 March emergency cut was not known; next known meeting 18 March
    assert df.loc["2020-03-02", "days_to_fomc_norm"] == pytest.approx(16 / 30)
    # 2008-01-14: next known FOMC was 30 January, not the 22 January emergency cut
    assert df.loc["2008-01-14", "days_to_fomc_norm"] == pytest.approx(16 / 30)
    # 2020-04-01: the 9 April emergency OPEC+ meeting was not yet called
    assert df.loc["2020-04-01", "opec_meeting_week"] == 0.0


def test_kelly_rule_matches_policy_formula():
    from src.pipelines import kelly_rule_policy, V3_CONFIG, _regime_obs_offset
    caps = np.array([0.5, 0.2, 0.0], dtype=np.float32)
    act = kelly_rule_policy({"kelly_caps": caps})
    off = _regime_obs_offset(V3_CONFIG)
    obs = np.zeros(off + 3 + 5, dtype=np.float32)
    obs[0], obs[1] = -0.002, 0.03                      # μ, σ
    obs[off:off + 3] = [0.5, 0.5, 0.0]
    expected = -min(0.35 * 0.002 / 0.03 ** 2, 1.0)      # sign(μ) · frac · |μ/σ²|
    assert act(obs)[0] == pytest.approx(expected, rel=1e-5)
    obs[off:off + 3] = [0.0, 0.0, 1.0]                 # pure crisis regime → flat
    assert act(obs)[0] == 0.0


# ── Phase 3: skill-calibrated training ───────────────────────────────────────

def test_skill_features_are_causal():
    """Feature at row t uses pairs (μ_s, r_{s+1}) with s+1 ≤ t only."""
    from src.skill import skill_features
    rng = np.random.default_rng(1)
    T, t = 400, 250
    mu, r = rng.normal(0, 1e-3, T), rng.normal(0, 2e-2, T)
    base = skill_features(mu, r)
    mu2, r2 = mu.copy(), r.copy()
    mu2[t:] = rng.normal(0, 1e-3, T - t)          # μ_t pairs with r_{t+1}: not yet realised
    r2[t + 1:] = rng.normal(0, 2e-2, T - t - 1)
    np.testing.assert_array_equal(base[:t + 1], skill_features(mu2, r2)[:t + 1])
    # and r_t itself is used at row t (realised at its close)
    r3 = r.copy(); r3[t] = -r3[t]
    assert not np.array_equal(base[t], skill_features(mu, r3)[t])
    # perfect / anti forecasts → ±1 hit feature
    assert skill_features(np.roll(r, -1), r)[300, 0] == pytest.approx(1.0)
    assert skill_features(-np.roll(r, -1), r)[300, 0] == pytest.approx(-1.0)


def test_oof_forecasters_never_see_their_block(data, monkeypatch):
    """Each OOF block is predicted by forecasters fitted strictly before it."""
    import src.forecasters as F
    from src import skill
    from src.pipelines import V3_CONFIG
    df = data[0].iloc[:1500]
    fits = []

    class Fake:
        def __init__(self, name): self.name = name
        def fit(self, d, sample_weights=None):
            self.last = d.index[-1]; fits.append(self.last); return self
        def predict_mu_sigma(self, d):
            out = np.ones((len(d), 2), dtype=np.float32)
            out[d.index <= self.last] = np.nan    # must never be returned
            return out

    names = ["lstm", "transformer", "xgboost", "cnn", "garch"]
    monkeypatch.setattr(F, "build_default_forecasters",
                        lambda *a, **k: [Fake(n) for n in names])
    rp = np.full((len(df), 3), 1 / 3)
    mus, sigs, start = skill.fit_predict_oof(df, data[1], rp, {"labels": ["trend", "volatile", "crisis"]},
                                             V3_CONFIG, n_folds=4)
    assert np.isnan(mus[:start]).all()
    assert np.isfinite(mus[start:]).all() and np.isfinite(sigs[start:]).all()
    b = skill.oof_boundaries(len(df), 4)
    assert b[0] == start and b[-1] == len(df)
    for k, lo in enumerate(b[:-1]):
        assert all(f == df.index[lo - 1] for f in fits[5 * k:5 * k + 5])


def test_skill_env_randomisation_and_layout(data):
    """Obs = HybridForecastEnv obs + 2 skill features; s = 0 reproduces OOF."""
    from src.constraint_ppo import HybridForecastEnv
    from src.ensemble import RegimeAwareEnsemble
    from src.skill import SkillAwareEnv
    df, features, splits, cfg = data
    with contextlib.redirect_stdout(io.StringIO()):
        tr, _, _ = WalkForwardEnvFactory(df, features, splits, cfg).get_split(SPLIT)
    T, rng = len(tr.df), np.random.default_rng(0)
    oof = rng.normal(0, 1e-3, (T, 5)).astype(np.float32)
    ins = rng.normal(0, 1e-3, (T, 5)).astype(np.float32)
    sig = np.full((T, 5), 0.02, np.float32)
    rp = np.full((T, 3), 1 / 3, np.float32)
    y = np.roll(tr.df["log_return"].values, -1); y[-1] = np.nan
    ens = RegimeAwareEnsemble(n_regimes=3, n_forecasters=5).fit(oof, rp, y)
    ref = HybridForecastEnv(tr, oof, sig, rp, ens, use_ewma_corr=True)
    env = SkillAwareEnv(tr, oof, sig, rp, ens, mus_in_sample=ins, p_zero=0.5, rng_seed=3,
                        use_ewma_corr=True)
    assert env.observation_space.shape[0] == ref.observation_space.shape[0] + 2
    levels = set()
    for _ in range(20):
        o, _ = env.reset(seed=0)
        o_ref, _ = ref.reset(seed=0)
        levels.add(env.skill_level)
        if env.skill_level == 0.0:
            np.testing.assert_allclose(o[:-2], o_ref, rtol=1e-6)
        else:
            want = env.skill_level * ins + (1 - env.skill_level) * oof
            np.testing.assert_allclose(env.forecast_mus, want, rtol=1e-5)
    assert 0.0 in levels and len(levels) > 3
