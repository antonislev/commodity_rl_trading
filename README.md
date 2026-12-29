# Forecast-Conditioned RL Position Sizing for WTI Crude Oil

Graduating thesis — Antonis Leveidiotis, University of Piraeus.

Daily WTI crude-oil futures (2006 → 2024-04, roll-adjusted with EIA NYMEX contract settles; out-of-sample 2009-01 → 2024-04), 33 expanding-window walk-forward
splits with 6-month test periods (31 evaluated; splits 1–2 have < 3 years of
training data). An RL agent (PPO, and SAC) sizes positions from a supervised
forecaster ensemble, HMM regime probabilities and risk features.

## Status (2026-12-27)

| Phase | Content | State |
|---|---|---|
| 1 | Remove look-ahead / evaluation bugs, parallel runner, causality tests | done (branch `thesis-final`) |
| 2 | Leak-free baselines: B&H, momentum, vol-momentum, Standard PPO, v3, forecast-Kelly rule (v3 without PPO) — 3 seeds | ready to run |
| 3 | Skill-calibrated training: out-of-fold forecasts, forecast-skill randomisation, causal skill feature; PPO + SAC | in development |
| 4 | Statistics and figures (notebooks 10–11, ready) and write-up | notebooks built, awaiting results |

**All numbers produced before Phase 1 (notebooks 03–08, `results/legacy/`)
are superseded** — they were affected by the issues below and are kept only
as development history (`docs/development_history.md`).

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
| P&L computed as position × **log** return | every long day understated by ≈ σ²/2 (≈ 9 %/yr for WTI), shorts flattered by the same; B&H Sharpe 2009–24: 0.06 → 0.29 after the fix |
| 179 exchange holidays forward-filled as trading days | fake zero-return days, agents traded on closed days, ≈ 261 rows per "252-day" year |
| Calendar features counted down to unannounced emergency FOMC / OPEC meetings (e.g. 2020-03-03, 2020-03-15) | up to 30 days of look-ahead on those events; rebuilt from scheduled meetings (`src/calendar_events.py`) |
| Rule-baseline momentum divided by the −37.63 settle for a month after 2020-04-20 | wrong momentum signs (e.g. 2020-05-19) |

Hyper-parameters and reward weights were tuned in notebook 05 on test years
2009–2011 (evaluation splits 3–8); notebook 10 reports every headline number
with and without that window.

Known remaining limitation addressed in Phase 3: PPO and the ensemble are
trained on **in-sample** forecasts (e.g. XGBoost train corr ≈ 0.8–0.95, test
≈ 0), the "forecast-skill gap".  Phase 2 ensemble: rank IC 0.26 / hit 58.3 %
in-sample vs 0.003 / 50.2 % on traded test days, and v3 (Sharpe −0.33) is
indistinguishable from the no-RL forecast-Kelly rule (−0.29, p = 0.88).

**Phase 3 — skill-calibrated training** (`src/skill.py`): (1) expanding-window
out-of-fold forecasts on the training window, so the ensemble and the agent
learn from honest forecasts; (2) a causal skill feature (rolling hit rate and
correlation of μ̂ₜ with rₜ₊₁, warm from the first test day); (3) forecast-skill
randomisation, μ = s·μ_in-sample + (1−s)·μ_OOF per episode, so the agent must
learn *conditional* trust.  Agents: `oof_ppo` (1+2, ablation), `skill_ppo` and
`skill_sac` (1+2+3).  Forecaster fits are cached in `results/cache/oof/`.

## Layout

```
src/
  data.py            dataset loading + documented data fixes
  environment.py     CommodityTradingEnv, WalkForwardEnvFactory
  forecasters.py     LSTM, Transformer, XGBoost, CNN, GARCH
  regime_hmm.py      Gaussian HMM, causal forward filter
  ensemble.py        regime-aware forecaster ensemble
  constraint_ppo.py  HybridForecastEnv + Kelly-constrained PPO policy
  skill.py           Phase 3: OOF forecasts, skill features, skill randomisation
  pipelines.py       per-split train/eval for every agent (final experiments)
  analysis.py        Sharpe CIs, PSR/DSR, Ledoit–Wolf tests, tail-risk metrics
  plotting.py        thesis figure style, fixed colour per model
  ara_ppo_v2.py, callbacks_v2.py   v2 MoE agent (history, used by NB07)
experiments/
  run_walkforward.py parallel, resumable walk-forward runner
tests/
  test_causality.py  perturbation tests: future data cannot change time-t inputs
  test_analysis.py   checks of the statistics
configs/             best_env_config.yaml is used by the final pipeline; the rest by notebooks 03–07
data/                raw + processed (5 commodities), WTI features, walk-forward splits
docs/                development_history.md: iterations v1 → v3.5, bug log, references
notebooks 01–08      data, features, and the development history (guarded: do not re-run)
10_final_results     results chapter: all tables and figures from results/final/
11_data_and_method_figures   data + methodology chapter figures
results/final/       leak-free experiment outputs (Phases 2–3)
results/legacy/      pre-fix numbers of notebooks 04–09 (figures are inside the notebooks)
```

## Reproduce

```bash
C:\Python313\python.exe -m pip install -r requirements.txt
C:\Python313\python.exe -m pytest tests -q                 # causality + statistics tests
C:\Python313\python.exe experiments\run_walkforward.py ^
    --agents buy_hold momentum vol_momentum std_ppo v3_naive kelly_rule --seeds 0 1 2 --workers 7
C:\Python313\python.exe experiments\run_walkforward.py ^
    --agents oof_ppo skill_ppo skill_sac --seeds 0 1 2 --workers 7       # Phase 3, ≈ 8–9 h
```

Results: `results/final/<agent>/seed<k>/split<NN>.json` with per-split
metrics and the full daily test-period return series. A 31-split × 3-seed
run of the RL agents takes ≈ 9 h on 7 cores (Ryzen 7 5800H).

Notebooks 01–08 start with a guard cell, so *Run All* cannot overwrite the
data or results (01–02 would re-download Yahoo data, which gets revised).
