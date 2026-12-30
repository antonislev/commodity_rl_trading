"""Causality and accounting checks for the sim-to-real carry agent."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import sim2real as S          # noqa: E402


@pytest.fixture(scope="module")
def real():
    return S.real_market(ROOT)


@pytest.fixture(scope="module")
def cfg():
    return S.load_config(ROOT)


def test_obs_features_causal(real):
    r, c, s = real.r.values.copy(), real.carry.values.copy(), real.slope.values.copy()
    t = 5000
    X0 = S.obs_features(r, c, s)
    rng = np.random.default_rng(0)
    r[t + 1:] += rng.normal(0, 0.05, len(r) - t - 1)
    c[t + 1:] += 1.0
    s[t + 1:] -= 1.0
    X1 = S.obs_features(r, c, s)
    np.testing.assert_array_equal(X0[: t + 1], X1[: t + 1])
    assert not np.array_equal(X0[t + 1:], X1[t + 1:])


def test_vol_scale_causal(real):
    r = real.r.values.copy()
    k0 = S.vol_scale(r, 0.10)
    r[6001:] *= 5
    np.testing.assert_array_equal(k0[:6001], S.vol_scale(r, 0.10)[:6001])


def test_real_returns_rolled(real):
    """Roll days ~12/yr; investable roll-day returns look like ordinary days."""
    yrs = (real.index[-1] - real.index[0]).days / 365.25
    assert 11.5 < real.is_roll.sum() / yrs < 12.5
    a = real.r.abs()
    assert a[real.is_roll == 1].median() < 1.2 * a[real.is_roll == 0].median()


def test_replay_accounting(real, cfg):
    """Buy & hold: decision at t earns r_{t+1}; position ramps 0.5 -> 1;
    costs: 6 bp per unit traded + roll cost on roll days."""
    log = S.run_rule_on_real("buy_hold", real, cfg, "1990-01-02", "1990-12-31")
    assert log.index[0] >= pd.Timestamp("1990-01-02")
    assert log.position.iloc[0] == pytest.approx(0.5)
    assert (log.position.iloc[1:] == 1.0).all()
    e = cfg["env"]
    exp = log.position * log.market_ret - real.is_roll.reindex(log.index) * e["roll_cost"]
    exp.iloc[0] -= 0.5 * e["cost_per_unit"]
    exp.iloc[1] -= 0.5 * e["cost_per_unit"]
    np.testing.assert_allclose(log.port_ret.values, exp.values, atol=1e-12)


def test_policy_sees_only_past(real, cfg):
    """A policy that peeks would change its decision when the future changes."""
    class Spy:
        def __init__(self):
            self.obs = []

        def predict(self, o, deterministic=True):
            self.obs.append(np.array(o))
            return np.array([float(o[0] > 0)]), None
    a, b = Spy(), Spy()
    S.run_policy_on_real(a, real, cfg, "2000-01-03", "2000-03-31")
    fut = real.copy()
    fut.loc["2000-04-01":, ["r", "carry", "slope"]] *= -3
    S.run_policy_on_real(b, fut, cfg, "2000-01-03", "2000-03-31")
    np.testing.assert_array_equal(np.array(a.obs), np.array(b.obs))


def test_synthetic_env_runs():
    p = os.path.join(ROOT, "results", "sim2real", "generator.json")
    if not os.path.exists(p):
        pytest.skip("run experiments/sim2real.py fit first")
    gen = S.CarryMarketGenerator.from_dict(json.load(open(p)))
    env = S.SynthCarryEnv(gen, S.load_config(ROOT), seed=0)
    o, _ = env.reset()
    assert o.shape == env.observation_space.shape
    for _ in range(300):
        o, r, done, _, _ = env.step(np.array([1.0]))
        assert np.isfinite(r) and np.all(np.isfinite(o))
        if done:
            break
    assert done
