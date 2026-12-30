# Reinforcement Learning for WTI Crude Oil Trading

Graduating thesis — Antonis Leveidiotis, University of Piraeus. Supervisor: K. Liagkouras.

Daily WTI crude-oil futures, roll-adjusted with EIA NYMEX contract settles. Out of sample
2009-01 → 2024-04 in 31 expanding-window walk-forward splits (6-month tests), 3 seeds.
Costs: 6 bp per unit traded + 4 bp per roll.

## Findings in one table

| Question | Answer | Where |
|---|---|---|
| Does the forecast-driven RL agent (ARA-PPO v3) beat buy & hold? | No. Sharpe −0.29 vs 0.16. No model differs significantly from B&H after Holm; SPA p = 0.84, PBO 0.74 | NB10 §1–5, `experiments/snooping_tests.py` |
| Why? | The forecasters have no out-of-sample skill (rank IC ≈ 0 vs ≈ 0.8 in sample). Earlier "wins" were look-ahead and roll-gap artefacts | NB10 §10–12, `experiments/roll_adjustment.py` |
| What does work? | Term-structure carry: Sharpe 0.32, max DD −21 % (B&H 0.16, −96 %) | NB10 §1, `experiments/curve_gate.py` |
| Why does carry work? | Theory of storage: carry pays when stocks are low (Sharpe 0.99 / 0.71 / −0.20 by stock tercile). Stocks explain the curve (t −8.3) but predict nothing beyond it | `experiments/crude_stocks.py` |
| Can RL find it on its own? | Yes: agents trained only on synthetic markets learn carry (β ≈ 0.76) and reach Sharpe 0.26 on real 1996–2024 | NB10 §14, `experiments/sim2real.py` |
| Can a structural storage model add an edge? | No. Pre-registered Gate A fails (t −1.26); the 2019–24 holdout was never opened | `planet/README.md` |

Every configuration ever run is counted in the deflated Sharpe (`N_TRIALS = 53`, NB10 cell 1),
including the ones shown only in the appendix tables.

## Thesis chapter → code

| Chapter | Notebook / script | Output |
|---|---|---|
| Data | `01_data_pipeline`, `02_feature_engineering`, `11_data_and_method_figures` | `results/final/figures/fig_data_*` |
| Method: walk-forward, environment, agents | `src/environment.py`, `src/pipelines.py`, `src/skill.py`, `experiments/run_walkforward.py` | `results/final/<agent>/seed<k>/` |
| Results: RL vs benchmarks | `10_final_results` §0–13 | `results/final/tables`, `results/final/figures` |
| Multiple testing | `experiments/snooping_tests.py` | `results/final/tables/{spa,mcs,pbo}.csv` |
| Carry and storage | `experiments/curve_gate.py`, `experiments/crude_stocks.py` | `results/crude_stocks/` |
| Sim-to-real | `experiments/sim2real.py`, NB10 §14 | `results/sim2real/` |
| Structural model (negative result) | `experiments/planet.py`, `src/planet/` | `results/planet/`, `planet/TRIALS.md` |

**Main text** — buy & hold, TSMOM 12M, carry, ARA-PPO v3, standard PPO, skill-calibrated PPO,
and the sim-to-real ensemble.
**Appendix** (`headline_appendix.csv`, `robustness.csv`, `pairwise_sharpe_tests.csv`) — 1M / 3M
momentum, vol-targeted B&H, Kelly rule, OOF-PPO, skill-SAC, the sim-to-real SAC and PPO
members, and the stock rules.

## Layout

```
src/            data, environment, forecasters, HMM, ensemble, PPO policy, skill, pipelines,
                analysis (statistics), plotting, sim2real, stocks, planet/
experiments/    one script per study (see table above)
tests/          no-look-ahead tests, statistics, sim2real, stocks, planet (pytest)
configs/        best_env_config.yaml (RL pipeline), features, sim2real, planet
data/           raw (Yahoo, EIA futures + weekly stocks), processed, features, splits
results/        final/ (walk-forward), sim2real/, crude_stocks/, planet/, cache/ (not tracked)
docs/           development_history.md (v1 → v3.5 and the bug log), thesis draft
archive/        superseded development history: notebooks 03–08, ARA-PPO v2 code,
                pre-fix results (legacy/), pre-roll-fix runs (prefix_roll/), old configs
logs/           run logs (not tracked)
```

## Reproduce

```bash
C:\Python313\python.exe -m pip install -r requirements.txt
C:\Python313\python.exe -m pytest tests -q
C:\Python313\python.exe experiments\run_walkforward.py --agents buy_hold momentum vol_momentum ^
    tsmom_12m bh_voltarget carry_rule std_ppo v3_naive kelly_rule oof_ppo skill_ppo skill_sac ^
    --seeds 0 1 2 --workers 7          # many hours; resumable (finished jobs are skipped)
C:\Python313\python.exe experiments\snooping_tests.py
C:\Python313\python.exe experiments\crude_stocks.py
C:\Python313\python.exe experiments\sim2real.py --help
C:\Python313\python.exe experiments\planet.py --help
```

Then run `10_final_results.ipynb`. Notebooks 01–02 have a guard cell: re-running them would
re-download Yahoo data, which gets revised.

## Bugs found and fixed (every number above is after the fixes)

Smoothed (two-sided) HMM probabilities; test windows that traded only 54 % of their days; the
2020-04-20 negative settle; P&L on log instead of simple returns (≈ 9 %/yr bias); 179 holidays
filled as trading days; calendar features that knew about emergency FOMC/OPEC meetings; and the
unadjusted CL=F roll gap, which standard PPO had learned to exploit. Details and before/after
numbers: `docs/development_history.md`, NB10 §10, `archive/results/prefix_roll/tables/roll_adjusted.csv`.
