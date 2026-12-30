# Planet agent (crude): trial log

Every design variant evaluated, including failures. The count feeds the deflated
Sharpe ratio and must be reported with any result. Dates are 2026-12-30 unless noted.

| # | Date | What | Data used | Outcome |
|---|---|---|---|---|
| 0 | 2026-12-30 | Crude stocks analysis (`experiments/crude_stocks.py`): stock-deviation rules `stocks_us`, `stocks_cushing`, `carry_x_stocks` | Stocks + curve, 1986–2024/04 (all years, incl. the later holdout) | Explanatory; counted as 3 trials in the thesis N_TRIALS. **Disclosure:** the stock→curve relation was looked at on 2019–2024 before the holdout was set. The planet's gap signal was never computed on those years. |
| 1 | 2026-12-30 | ABC calibration v1: prior as first written, 600 draws | Physical, 1991–2008 | Poor fit: ac52 0.08 vs 0.53 (data), seasonal amplitude 0.048 vs 0.076, s.d. of weekly change 0.0095 vs 0.013. Best distance 22.3. |
| 2 | 2026-12-30 | ABC calibration v2: + measurement noise `sigma_obs`, + seasonal scale `m_scale`, wider `rho` (to 0.999), narrower `sigma`, 1500 draws | Physical, 1991–2008 | Accepted. Best distance 9.1, median kept 18.7; all 7 moments within ~2 s.e. (worst ac52 0.24 vs 0.53, s.e. 0.16). No further tuning. |
| 3 | 2026-12-30 | Signal spreads changed from ln(F1/F2), ln(F1/F4) to tracked ln(F2/F3), ln(F3/F4) | None (design reasoning: F1 changes contract within the 4-week horizon) | Adopted before any gap was computed. |
| 4 | 2026-12-30 | Critic v1: SPEC softmin cuts, slope-only costate TD | Synthetic (prior planets), no market data | Failed on one planet: TD loss → 0.004 but price RMSE ≈ 0.95 price-s.d. (soft slope trained, hard cut used). |
| 5 | 2026-12-30 | Critic v2: monotone costate on 32 knots | Synthetic | One planet: RMSE 0.033 price-s.d. after 4,500 steps (τ 0.05). Adopted. Amortised run: τ 0.01, 150k steps. |
| 6 | 2026-12-30 | **Gate A** (pre-registered): pooled 4-week spread change on −z, controls us_dev, carry_level, spread_mr, trend_12m, is_34; 13-week block bootstrap | Curve 2009–2018 (development only) | **FAIL.** coef −0.0017, bootstrap t −1.26 (OLS t −2.86), 4/10 positive years; wrong sign. Model–market spread corr +0.45/+0.46, but the model sits ~0.6 pp/month deeper in contango and varies little (s.d. 0.47 pp). Per the SPEC the project stops here: no retuning, no holdout run. |
| 7 | 2026-12-30 | Screen before a Cushing-node planet: Gate A regression with raw Cushing seasonal stock deviation as signal (`experiments/planet_cushing_screen.py`); direction pre-registered | Curve + Cushing stocks 2009–2018 | **FAIL.** coef −0.0011, boot t −0.68, 4/10 positive years. Cushing rebuild not attempted. Planet line closed. |
| 8 | 2026-12-30 | Gate B amortised critic (seed 0), stopped at 80k/150k steps after Gate A failed | Synthetic | Price RMSE plateaued at 0.17–0.19 price-s.d. (target 0.05): not passed. Single-planet 0.033 (trial 5) stands. |

## Settings changed from the SPEC's *(start)* values

| Setting | SPEC | Used | Why |
|---|---|---|---|
| Commodity | natural gas, 5 nodes | WTI crude, 1 node (US commercial stocks) | Thesis scope; free EIA data; owner decision 2026-12-30 |
| Periods | 2010–16 / 2017–22 / 2023–26 | 1991–2008 / 2009–18 / 2019-01 → 2024-04-05 | EIA futures end 2024-04-05; owner decision 2026-12-30 |
| Gate A years | 4 of 6 positive | 7 of 10 positive | Same proportion, 10 development years |
| Critic | softmin cuts, value + slope loss | monotone costate knots, slope loss | Trial 4 |
| TD target | 4 sampled draws of z' | exact expectation over the 7 Rouwenhorst states | Same shock process as the exact solver |
| Target update τ | 0.005 | 0.01 | Solver setting (Gate B uses no market data) |
| Steps | 200k | 150k | Run time |
