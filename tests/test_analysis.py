"""Sanity tests for src/analysis.py statistics."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import analysis as A   # noqa: E402


@pytest.fixture
def gauss():
    rng = np.random.default_rng(1)
    return rng.normal(0.0004, 0.01, 4000)      # true annual SR ≈ 0.635


def test_sharpe_and_se(gauss):
    sr = A.sharpe(gauss)
    se = A.sharpe_se_mertens(gauss) * np.sqrt(252)
    assert abs(sr - 0.635) < 2.5 * se                # within sampling error
    assert 0.2 < se < 0.3                            # ≈ sqrt(252/4000) = 0.25


def test_psr_monotone(gauss):
    assert A.psr(gauss, 0.0) > A.psr(gauss, 0.5) > A.psr(gauss, 1.5)
    assert 0.0 <= A.psr(-gauss, 0.0) < 0.05


def test_dsr_below_psr(gauss):
    d, sr0 = A.dsr(gauss, n_trials=20, var_trial_sr_ann=0.25)
    assert sr0 > 0 and d < A.psr(gauss, 0.0)


def test_sharpe_diff_test_symmetry_and_null(gauss):
    rng = np.random.default_rng(2)
    other = rng.normal(0.0004, 0.01, 4000)
    t1 = A.sharpe_diff_test(gauss, other)
    t2 = A.sharpe_diff_test(other, gauss)
    assert t1["diff_ann"] == pytest.approx(-t2["diff_ann"])
    assert t1["p_value"] == pytest.approx(t2["p_value"])
    assert A.sharpe_diff_test(gauss, gauss * 2.0)["diff_ann"] == pytest.approx(0.0, abs=1e-9)


def test_bootstrap_ci_covers_point(gauss):
    lo, hi = A.bootstrap_ci(gauss, n_boot=500)
    assert lo < A.sharpe(gauss) < hi
    assert 0.6 < hi - lo < 1.4                       # ≈ ±1.96 × 0.25


def test_holm():
    adj = A.holm([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])


def test_drawdown_and_metrics():
    r = np.array([0.1, -0.5, 0.2, 0.0])
    dd = A.drawdown_series(r)
    assert dd.min() == pytest.approx(-0.5)
    assert A.max_dd_duration(r) == 3
    m = A.metrics(r, pos=np.array([1, 1, -1, 0]))
    assert m["exposure"] == pytest.approx(0.75)
