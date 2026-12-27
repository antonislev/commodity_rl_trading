# Forecast-Conditioned RL Position Sizing for WTI Crude Oil

Graduating thesis — Antonis Leveidiotis, University of Piraeus.

Daily WTI crude-oil futures (2005–2024), 33 expanding-window walk-forward
splits with 6-month test periods (31 evaluated; splits 1–2 have < 3 years of
training data). An RL agent (PPO, and SAC) sizes positions from a supervised
forecaster ensemble, HMM regime probabilities and risk features.

## Status (2026-12-27)

| Phase | Content | State |
|---|---|---|
| 1 | Remove look-ahead / evaluation bugs, parallel runner, causality tests | done (branch `thesis-final`) |
| 2 | Leak-free baselines: B&H, momentum, vol-momentum, Standard PPO, v3 — 3 seeds | ready to run |
| 3 | Skill-calibrated training: out-of-fold forecasts, forecast-skill randomisation, causal skill feature; PPO + SAC | in development |
| 4 | Statistics (bootstrap CIs, paired tests, deflated Sharpe) and write-up | planned |

**All numbers produced before Phase 1 (notebooks 03–08, `HANDOFF.md`,
`results/legacy/`) are superseded** — they were affected by
the issues below and are kept only as development history.

## Issues fixed in Phase 1

| Issue | Effect on old results |
|---|---|
| HMM regime probabilities were *smoothed* (forward–backward) | look-ahead into regime features, ensemble weights and the crisis kill-switch |
| Test env used the first 60 test days only as lookback | ~46 % of every test window never traded |
| 2020-04-20/21 (negative settle) returns forward-filled as −8.4 % each (real move: −60 %) | wrong P&L in split 25; fixed by booking the move at the next positive settle |
| Base env observation ended one day before the decision day | Standard PPO handicapped vs. v3 |
| EWMA reliability compared μ(t→t+1) with the return of day t | reliability/OOD signal measured the wrong thing |
| Drawdown termination active at test time | truncated test periods (e.g. B&H 2020: 11 days) |
| Roll cost only charged on trade days; Sharpe = CAGR / vol | minor cost and metric bias |
| Ensemble temperature scale and GARCH back-cast used the test window | minor look-ahead |

Known remaining limitation addressed in Phase 3: PPO and the ensemble are
trained on **in-sample** forecasts (e.g. XGBoost train corr ≈ 0.8–0.95, test
≈ 0), the "forecast-skill gap".

## Layout

```
src/
  data.py            dataset loading + documented data fixes
  environment.py     CommodityTradingEnv, WalkForwardEnvFactory
  forecasters.py     LSTM, Transformer, XGBoost, CNN, GARCH
  regime_hmm.py      Gaussian HMM, causal forward filter
  ensemble.py        regime-aware forecaster ensemble
  constraint_ppo.py  HybridForecastEnv + Kelly-constrained PPO policy
  pipelines.py       per-split train/eval for every agent (final experiments)
  ara_ppo_v2.py, callbacks_v2.py   v2 MoE agent (history, used by NB07)
experiments/
  run_walkforward.py parallel, resumable walk-forward runner
tests/
  test_causality.py  perturbation tests: future data cannot change time-t inputs
configs/             env + PPO hyper-parameters (best_env_config.yaml is used)
data/                raw / processed / features parquet files
notebooks 01–08      data, features, and the v1 → v2 → v3 development history
results/final/       leak-free experiment outputs (Phases 2–3)
results/legacy/      pre-fix outputs of notebooks 03–09 (development history only)
```

## Reproduce

```bash
C:\Python313\python.exe -m pip install -r requirements.txt
C:\Python313\python.exe -m pytest tests -q                 # causality tests
C:\Python313\python.exe experiments\run_walkforward.py ^
    --agents buy_hold momentum vol_momentum std_ppo v3_naive --seeds 0 1 2 --workers 7
```

Results: `results/final/<agent>/seed<k>/split<NN>.json` with per-split
metrics and the full daily test-period return series. A 31-split × 3-seed
run of the RL agents takes ≈ 10 h on 7 cores (Ryzen 7 5800H).

Do **not** re-run notebooks 01–02 during the experiments: they re-download
Yahoo data, which can be revised and would change the dataset under the
results.
