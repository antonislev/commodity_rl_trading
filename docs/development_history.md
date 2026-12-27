# Development history (2025 – 2026)

Condensed from the former `HANDOFF.md`. **All numbers below come from the
pre-fix pipeline** (smoothed-HMM look-ahead, ~54 % of each test window
evaluated, forward-filled April-2020 returns; see `README.md`) and are kept
only to document how the design evolved. Final results:
`10_final_results.ipynb`.

## Iterations

| Version | Notebook | Idea | Outcome (pre-fix) |
|---|---|---|---|
| Standard PPO | 06 | SB3 PPO on the raw 60 × 47 window | mean split Sharpe +0.56 (16 splits) |
| ARA-PPO v1 | 04, 06 | regime-gated extractor, adaptive clip, regime-decomposed critic | −0.46: entropy collapse |
| v2.0 | 07 | mixture-of-experts actor with hard gate | always flat (argmax picked the flat expert) |
| v2.1 | 07 | log-std floor, stability fixes | — |
| v2.2 | 07 | soft gating, direction-change penalty | +0.23 mean, −0.49 median, worst DD −78 % (33 splits) |
| v2.3 / 2.3a / 2.3c | 07 | differential-Sharpe reward; HMM regime features | negative on partial runs; DSR reward over-amplified |
| v2.4 | 07 | HMM + FiLM conditioning | −2.07 on split 3, rolled back |
| v3.0 | 08 | 5 supervised forecasters + HMM ensemble → compact Kelly-bounded PPO | +0.07 mean, worst DD −84 % |
| v3.1 | 08 | fractional Kelly, regime Kelly caps, volatility targeting | better drawdowns (partial) |
| v3.2 | 08 | OOD attenuation, EWMA forecast reliability | OOD fired constantly (threshold bug) |
| v3.3 | 08 | percentile OOD, chop detector, σ-floor, regime-specialised training | +0.09 mean, first positive median |
| v3.4 / 3.5 | 08 | tuned attenuation; consensus-danger (groupthink × falling hit rate) | +0.39 mean, +0.47 median over 31 splits; Standard PPO on the same splits: +0.48 |

Each v3 step was motivated by a failure diagnosed in the previous one. The
Phase-1 audit (Dec 2026) then showed that part of the v3 gains came from the
look-ahead and evaluation issues listed in `README.md`, and that the deeper
cause of v3's "confidently wrong at reversals" failures is that PPO and the
ensemble were trained on **in-sample** forecasts (the forecast-skill gap).

## Bug log

| Bug | Symptom | Fix |
|---|---|---|
| Hard argmax gate (v2.0) | Sharpe exactly 0 on all splits | soft gating in `HybridMoEActionNet.forward` |
| Jupyter auto-save with stale state | edits to notebooks reverted | close kernels before editing on disk; run guards in notebooks 01–08 |
| HMM EM divergence | `startprob_ must sum to 1` | 5 seeded retries + uniform fallback (`regime_hmm.py`) |
| Fixed OOD threshold | position shrunk every day | percentile of training disagreement |
| DSR reward explosion | reward spikes | variance floor 1e-6, clip ±10 |
| Duplicate HMM states | two identical regimes | 3 states; duplicates left inert |
| Forecaster over-fitting | confident wrong forecasts on early splits | early stopping, dropout 0.3, weight decay |
| Windows console encoding | `cp1252 can't encode` | `PYTHONIOENCODING=utf-8` |
| Gradient through Kelly multiplier | PPO dominated by high-Kelly days | `kelly.detach()` |
| Seven stacked multiplicative attenuators | positions shrunk to ~1/20 | reduced to five layers (still very small exposure) |
| Smoothed HMM posteriors, partial test windows, April-2020 returns, stale baseline observation, EWMA off-by-one | inflated / biased results | Phase-1 fixes, see `README.md` and `tests/test_causality.py` |

## References

- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*, arXiv:1707.06347
- Haarnoja et al. (2018), *Soft Actor-Critic*, ICML
- Moody & Saffell (2001), *Learning to Trade via Direct Reinforcement*, IEEE TNN
- Lim, Zohren & Roberts (2019), *Enhancing Time-Series Momentum Strategies Using Deep Neural Networks*, J. Financial Data Science
- Hochreiter & Schmidhuber (1997), *Long Short-Term Memory*, Neural Computation
- Vaswani et al. (2017), *Attention Is All You Need*, NeurIPS
- Chen & Guestrin (2016), *XGBoost*, KDD
- Bollerslev (1986), *Generalized Autoregressive Conditional Heteroskedasticity*, J. Econometrics
- Hamilton (1989), *A New Approach to the Economic Analysis of Nonstationary Time Series*, Econometrica
- Kelly (1956), *A New Interpretation of Information Rate*, Bell System Technical Journal
- Thorp (1969), *Optimal Gambling Systems for Favorable Games*, Rev. Int. Statistical Institute
- Moskowitz, Ooi & Pedersen (2012), *Time Series Momentum*, J. Financial Economics
- López de Prado (2018), *Advances in Financial Machine Learning*, Wiley
- Bailey & López de Prado (2012), *The Sharpe Ratio Efficient Frontier* (PSR), J. Risk
- Bailey & López de Prado (2014), *The Deflated Sharpe Ratio*, J. Portfolio Management
- Ledoit & Wolf (2008), *Robust Performance Hypothesis Testing with the Sharpe Ratio*, J. Empirical Finance
- Politis & Romano (1994), *The Stationary Bootstrap*, JASA
- Mertens (2002), *Comments on Variance of the IID Estimator in Lo (2002)*, working paper
- Holm (1979), *A Simple Sequentially Rejective Multiple Test Procedure*, Scand. J. Statistics
- Perez et al. (2018), *FiLM: Visual Reasoning with a General Conditioning Layer*, AAAI
