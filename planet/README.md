# Planet agent, crude-oil version

Adapted from `SPEC.md` (natural gas) to WTI crude, one storage node, free EIA data.

**Question.** A planner that runs US crude storage optimally, learning from no price
patterns, implies a futures curve. When the market's calendar spreads differ from
the planner's, do they move back towards it over the next 4 weeks, beyond what
carry, stocks, spread mean reversion and trend already predict?

| Piece | File |
|---|---|
| Config (periods, priors, gates) | `configs/planet.yaml` |
| Data, point-in-time, holdout lock | `src/planet/data.py` |
| Planet model + exact solver (endogenous grid) | `src/planet/model.py` |
| Physical calibration (ABC, 24 planets) | `src/planet/calibrate.py` |
| RL critic: monotone costate network, costate TD | `src/planet/critic.py` |
| Curve, gap, z-score | `src/planet/signal.py` |
| Runner | `experiments/planet.py` |
| Tests | `tests/test_planet.py` |
| Trial log, price ledger | `planet/TRIALS.md`, `planet/PRICE_LEDGER.md` |

**Periods.** Calibration 1991–2008 (physical data only). Development 2009–2018, with
planets refitted each January on physical data up to the previous December.
**Holdout 2019-01 → 2024-04-05, locked** (`HoldoutLocked`) until one final run.

**Gates.**
- **A** (development): coefficient on −z, pooled over the F2/F3 and F3/F4 spreads, with controls B1–B4, bootstrap t ≥ 1 and positive in at least 7 of 10 years.
- **B** (solver): critic price RMSE ≤ 5 % of the price s.d. against the exact solution, on 500 states of the 24 held-out calibrated planets.

If Gate A fails, the project stops. Nothing is tuned to make it pass.

```
python experiments/planet.py calibrate     # ABC: 1991-2008 and yearly refits
python experiments/planet.py curves        # weekly planet curves 2004-2018
python experiments/planet.py gate-a
python experiments/planet.py critic        # Gate B
```

## Status (2026-12-30)

**Gate A: FAIL** on 2009–2018 (coef on −z −0.0017, bootstrap t −1.26, 4/10 positive years; see
`results/planet/gate_a.json` and trial 6 in `TRIALS.md`). As pre-registered, the project stops:
no trading rules, no SAC arm, no holdout run. The 2019–2024 holdout was never unlocked.
Gate B (critic vs exact DP) is reported separately as a methods result only.
Follow-up screen (trial 7): raw Cushing stock deviation in the same regression also fails
(boot t −0.68, 4/10 years), so the Cushing-node rebuild was not attempted. Gate B stopped at
80k steps with RMSE ≈ 0.19 price-s.d. (trial 8).
