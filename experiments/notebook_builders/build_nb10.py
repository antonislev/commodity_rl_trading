"""Builds 10_final_results.ipynb (results chapter of the thesis)."""
import json, sys, uuid

OUT = sys.argv[1]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {}, "execution_count": None,
                  "outputs": [], "source": s.strip("\n")})


md(r"""
# 10 — Final Results (thesis results chapter)

Every table and figure of the results chapter is produced here from the
leak-free walk-forward runs in `results/final/` (written by
`experiments/run_walkforward.py`). Nothing is trained in this notebook.

**Evaluation protocol**
* 31 expanding-window walk-forward splits, 6-month test windows, 2009-01 → 2024-12;
  the test windows are consecutive, so each model has one continuous
  out-of-sample daily track record (~4,000 days).
* Each RL model is trained with several seeds; point estimates use the
  equal-weight average of the seeds' daily returns, and the seed-to-seed
  dispersion is reported separately.
* Sharpe ratios are annualised `mean / std × √252` (rf = 0) on daily returns.

**Statistics used** (see `src/analysis.py`)

| Quantity | Method |
|---|---|
| Sharpe 95 % CI | stationary block bootstrap, mean block 21 days (Politis & Romano 1994) |
| P(SR > 0) | Probabilistic Sharpe Ratio, non-normal returns (Bailey & López de Prado 2012) |
| Selection-bias correction | Deflated Sharpe Ratio (Bailey & López de Prado 2014) |
| Model vs model | Ledoit & Wolf (2008) HAC test of equal Sharpe ratios, Holm-adjusted |
| Tail risk | CVaR 95 %, max drawdown + duration, Ulcer index, Omega(0) |
""")

code(r"""
import os, sys, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
warnings.filterwarnings('ignore')

ROOT = os.path.abspath('.')
while not os.path.isdir(os.path.join(ROOT, 'src')):
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)

from src import analysis as A
from src import plotting as P
from src.data import load_dataset

# ── Configuration ──────────────────────────────────────────────────────────
RESULTS_DIR = os.path.join(ROOT, 'results', 'final')     # 'results/demo' for a dry run
FIG_DIR     = os.path.join(RESULTS_DIR, 'figures')
TAB_DIR     = os.path.join(RESULTS_DIR, 'tables')
N_BOOT      = 2000
# Number of model configurations tried over the whole project (v1, v2.0–2.4,
# v3–v3.5, Standard PPO, ablations, Phase-3 variants).  Used by the DSR.
N_TRIALS    = 25
# Split 3 (2009 H1) overlaps the HPO test windows of notebook 05 →
# every headline number is also reported without it.
SPLIT3      = ('2009-01-03', '2009-07-03')
CRISES = {
    '2009 H1 recovery':   ('2009-01-03', '2009-07-02'),
    '2014–16 oil crash':  ('2014-07-01', '2016-02-11'),
    '2020 COVID crash':   ('2020-02-20', '2020-06-30'),
    '2022 Ukraine war':   ('2022-02-24', '2022-12-31'),
}

P.apply_style()
os.makedirs(FIG_DIR, exist_ok=True); os.makedirs(TAB_DIR, exist_ok=True)
daily, splits = A.load_runs(RESULTS_DIR)
ORDER  = [m for m in P.MODEL_COLORS if m in daily]          # fixed thesis order
AGENTS = [m for m in ORDER if m != 'buy_hold']
df, _, _ = load_dataset(ROOT)
print('Models found:', ', '.join(P.label(m) for m in ORDER))
""")

md("## 0 · Completeness check\nEvery model should have 31 splits per seed before the numbers are final.")
code(r"""
completeness = (splits.groupby(['agent', 'seed']).split.count()
                .unstack('seed').reindex(ORDER).rename(index=P.label))
completeness
""")

md(r"""
## 1 · Headline table
Point metrics on the seed-averaged daily return. `exposure` = mean |position|
(fraction of capital), so a high Sharpe at near-zero exposure is visible for
what it is.
""")
code(r"""
summary = A.summary_table(daily, ORDER, n_boot=N_BOOT)
summary_ex3 = A.summary_table(daily, ORDER, exclude=[SPLIT3], n_boot=N_BOOT)

# Deflated Sharpe: cross-model Sharpe variance as the trial dispersion
var_sr = float(np.var(summary.loc[AGENTS, 'sharpe'], ddof=1)) if len(AGENTS) > 1 else 0.25
summary['dsr'] = [A.dsr(daily[m]['ret'].mean(axis=1).values, N_TRIALS, var_trial_sr_ann=var_sr)[0]
                  for m in summary.index]
SR0 = A.dsr(daily[ORDER[0]]['ret'].mean(axis=1).values, N_TRIALS, var_trial_sr_ann=var_sr)[1]

COLS = {'sharpe': 'Sharpe', 'sharpe_ci_lo': 'CI low', 'sharpe_ci_hi': 'CI high',
        'sharpe_seed_sd': 'Seed SD', 'psr_0': 'PSR', 'dsr': 'DSR',
        'ann_return': 'Ann. ret', 'ann_vol': 'Ann. vol', 'sortino': 'Sortino',
        'max_drawdown': 'Max DD', 'max_dd_days': 'DD days', 'cvar_95': 'CVaR 95',
        'exposure': 'Exposure', 'turnover_ann': 'Turnover/yr'}
headline = summary[list(COLS)].rename(columns=COLS).rename(index=P.label)
headline['Sharpe ex-split3'] = summary_ex3['sharpe'].rename(index=P.label)

def fmt_table(t):
    pct = ['Ann. ret', 'Ann. vol', 'Max DD', 'CVaR 95', 'Exposure']
    f = {c: '{:.1%}' for c in pct if c in t}
    f.update({c: '{:.2f}' for c in t if c not in f})
    f.update({'DD days': '{:.0f}'})
    return t.style.format(f, na_rep='–')

headline.to_csv(os.path.join(TAB_DIR, 'headline.csv'))
fmt_table(headline).to_latex(os.path.join(TAB_DIR, 'headline.tex'), hrules=True)
print(f'Deflated-Sharpe benchmark SR0 = {SR0:.2f} (N_TRIALS={N_TRIALS})')
fmt_table(headline)
""")

md(r"""
## 2 · Out-of-sample equity and drawdowns
Left: as traded. The models run at very different risk levels (buy & hold
≈ 35 % vol), so the right panel rescales each track record to 10 % annual
volatility *ex post*. That is a presentation device that makes slopes
comparable (slope ∝ Sharpe), not a tradable strategy.
""")
code(r"""
def cum_log(r):
    return np.log1p(r).cumsum()

fig, axes = plt.subplots(2, 2, figsize=(13, 6.4), sharex=True,
                         gridspec_kw={'height_ratios': [3, 1.3], 'hspace': 0.08, 'wspace': 0.32})
for col, scaled in enumerate([False, True]):
    ax, axdd = axes[0, col], axes[1, col]
    ends = {}
    for m in ORDER:
        r = daily[m]['ret'].mean(axis=1)
        if scaled:
            r = r * (0.10 / (r.std() * np.sqrt(252) + 1e-12))
        lw, z = (1.1, 1) if m == 'buy_hold' else (1.6, 3)
        y = cum_log(r.values)
        ax.plot(r.index, y, color=P.color(m), lw=lw, zorder=z, label=P.label(m))
        axdd.plot(r.index, A.drawdown_series(r.values) * 100, color=P.color(m), lw=1.0, zorder=z)
        ends[m] = y
    ax.axhline(0, color=P.INK_3, lw=0.8)
    ax.set_title('As traded' if not scaled else 'Rescaled to 10 % annual volatility')
    ax.set_ylabel('Cumulative log return')
    axdd.set_ylabel('Drawdown (%)')
    axdd.xaxis.set_major_locator(mdates.YearLocator(3))
    axdd.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=len(ORDER),
           bbox_to_anchor=(0.5, 1.03))
P.save(fig, 'fig_equity_drawdown', FIG_DIR)
plt.show()
""")

md(r"""
## 3 · Sharpe ratios with uncertainty
Dots = point estimate (seed average), bars = 95 % block-bootstrap CI, small
marks = individual seeds. Dashed line: the Deflated-Sharpe benchmark SR₀,
i.e. the Sharpe ratio the best of `N_TRIALS` *skill-less* configurations
would be expected to reach by luck.
""")
code(r"""
s = summary.sort_values('sharpe')
fig, ax = plt.subplots(figsize=(8, 0.5 * len(s) + 1.2))
for i, m in enumerate(s.index):
    c = P.color(m)
    ax.plot([s.loc[m, 'sharpe_ci_lo'], s.loc[m, 'sharpe_ci_hi']], [i, i], color=c, lw=2.2,
            solid_capstyle='round', alpha=0.45)
    seeds = [A.sharpe(daily[m]['ret'][c_].dropna()) for c_ in daily[m]['ret'].columns]
    ax.plot(seeds, [i] * len(seeds), '|', color=c, ms=9, mew=1.2)
    ax.plot(s.loc[m, 'sharpe'], i, 'o', color=c, ms=8, mec='white', mew=1.5, zorder=4)
    ax.annotate(f"{s.loc[m, 'sharpe']:+.2f}", (s.loc[m, 'sharpe_ci_hi'], i), xytext=(6, 0),
                textcoords='offset points', va='center', fontsize=8.5, color=P.INK_2)
ax.axvline(0, color=P.INK_3, lw=0.8)
ax.axvline(SR0, color=P.INK_2, lw=0.8, ls=(0, (4, 3)))
ax.text(SR0, 1.01, ' SR₀ (deflated)', transform=ax.get_xaxis_transform(),
        fontsize=8, color=P.INK_2, va='bottom')
ax.set_yticks(range(len(s)), [P.label(m) for m in s.index])
ax.set_xlabel('Annualised Sharpe ratio (2009–2024, out of sample)')
ax.grid(axis='y', visible=False)
P.save(fig, 'fig_sharpe_ci', FIG_DIR)
plt.show()
""")

md(r"""
## 4 · Pairwise model comparison
Ledoit–Wolf (2008) test of equal Sharpe ratios on the same days (HAC
standard errors), Holm-adjusted over all pairs. `diff` = Sharpe(a) − Sharpe(b).
""")
code(r"""
pairs = A.pairwise_tests(daily, ORDER)
pairs_disp = pairs.assign(a=pairs.a.map(P.label), b=pairs.b.map(P.label))
pairs_disp.to_csv(os.path.join(TAB_DIR, 'pairwise_sharpe_tests.csv'), index=False)

n = len(ORDER)
mat = np.full((n, n), np.nan); pm = np.full((n, n), np.nan)
for _, r in pairs.iterrows():
    i, j = ORDER.index(r.a), ORDER.index(r.b)
    mat[i, j], mat[j, i] = r.diff_ann, -r.diff_ann
    pm[i, j] = pm[j, i] = r.p_holm
fig, ax = plt.subplots(figsize=(1.0 * n + 2.5, 0.8 * n + 1.5))
lim = np.nanmax(np.abs(mat)) if np.isfinite(mat).any() else 1
im = ax.imshow(mat, cmap=P.DIVERGING, vmin=-lim, vmax=lim)
for i in range(n):
    for j in range(n):
        if i != j and np.isfinite(mat[i, j]):
            star = '**' if pm[i, j] < 0.01 else '*' if pm[i, j] < 0.05 else ''
            ax.text(j, i, f'{mat[i, j]:+.2f}{star}', ha='center', va='center', fontsize=8,
                    color='white' if abs(mat[i, j]) > 0.6 * lim else P.INK)
lbl = [P.label(m) for m in ORDER]
ax.set_xticks(range(n), lbl, rotation=35, ha='right'); ax.set_yticks(range(n), lbl)
ax.grid(False)
ax.set_title('Sharpe difference, row − column   (* p<0.05, ** p<0.01, Holm)')
fig.colorbar(im, ax=ax, shrink=0.8, label='Δ Sharpe')
P.save(fig, 'fig_pairwise', FIG_DIR)
plt.show()
pairs_disp.round(3)
""")

md(r"""
## 5 · Per-split Sharpe (where does each model win or lose?)
Six-month Sharpe ratios are noisy (±2 is common), so read this for patterns
across time, not for single cells. Colour is clipped at ±4.
""")
code(r"""
heat = (splits.groupby(['agent', 'split']).sharpe.mean().unstack('split').reindex(ORDER))
starts = splits.drop_duplicates('split').set_index('split').test_start.reindex(heat.columns)
fig, ax = plt.subplots(figsize=(14, 0.45 * len(ORDER) + 1.3))
im = ax.imshow(heat.values.clip(-4, 4), cmap=P.DIVERGING, vmin=-4, vmax=4, aspect='auto')
ax.set_yticks(range(len(ORDER)), [P.label(m) for m in ORDER])
ax.set_xticks(range(heat.shape[1]), [str(s)[:7] for s in starts], rotation=90, fontsize=7.5)
ax.grid(False)
fig.colorbar(im, ax=ax, pad=0.01, label='Sharpe (6-month window)')
P.save(fig, 'fig_split_heatmap', FIG_DIR)
plt.show()
""")

md("## 6 · Rolling one-year Sharpe\nSmall multiples, one per model; buy & hold in grey as the common reference.")
code(r"""
def rolling_sharpe(r, w=252):
    return r.rolling(w).mean() / r.rolling(w).std() * np.sqrt(252)

bh = rolling_sharpe(daily['buy_hold']['ret'].mean(axis=1)) if 'buy_hold' in daily else None
k = len(AGENTS); ncol = 2 if k > 1 else 1; nrow = int(np.ceil(k / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.3 * nrow), sharex=True, sharey=True, squeeze=False)
for ax, m in zip(axes.flat, AGENTS):
    if bh is not None:
        ax.plot(bh.index, bh, color=P.color('buy_hold'), lw=0.9)
    rs = rolling_sharpe(daily[m]['ret'].mean(axis=1))
    ax.plot(rs.index, rs, color=P.color(m), lw=1.5)
    ax.axhline(0, color=P.INK_3, lw=0.8)
    ax.set_title(P.label(m), fontsize=10)
for ax in axes.flat[k:]:
    ax.set_visible(False)
for ax in axes[:, 0]:
    ax.set_ylabel('Sharpe (252d)')
P.save(fig, 'fig_rolling_sharpe', FIG_DIR)
plt.show()
""")

md(r"""
## 7 · Crisis periods
Return and drawdown inside four major oil-market episodes.
""")
code(r"""
crisis = A.period_table(daily, ORDER, CRISES)
crisis.to_csv(os.path.join(TAB_DIR, 'crisis_periods.csv'), index=False)
names = list(CRISES)
fig, axes = plt.subplots(1, len(names), figsize=(13, 0.42 * len(ORDER) + 1.4), sharey=True)
for ax, name in zip(axes, names):
    sub = crisis[crisis.period == name].set_index('agent').reindex(ORDER[::-1])
    ax.barh(range(len(sub)), sub.total_return * 100, color=[P.color(m) for m in sub.index], height=0.7)
    ax.axvline(0, color=P.INK_3, lw=0.8)
    ax.set_title(name, fontsize=10)
    ax.set_xlabel('Total return (%)')
    ax.grid(axis='y', visible=False)
axes[0].set_yticks(range(len(ORDER)), [P.label(m) for m in ORDER[::-1]])
P.save(fig, 'fig_crisis', FIG_DIR)
plt.show()
crisis.pivot(index='agent', columns='period', values='total_return').reindex(ORDER).rename(index=P.label).style.format('{:.1%}')
""")

md(r"""
## 8 · Performance by volatility regime
Days are bucketed by 21-day realised volatility relative to its own
expanding-window terciles, so the bucket is known at decision time (causal).
""")
code(r"""
vol = df['realized_vol_21d']
lo_q = vol.expanding(252).quantile(1/3).shift(1)
hi_q = vol.expanding(252).quantile(2/3).shift(1)
regime = pd.Series(np.where(vol <= lo_q, 'low vol', np.where(vol >= hi_q, 'high vol', 'mid vol')),
                   index=vol.index).where(lo_q.notna())
cond = A.conditional_table(daily, ORDER, regime, label='regime')
cond.to_csv(os.path.join(TAB_DIR, 'vol_regimes.csv'), index=False)
buckets = ['low vol', 'mid vol', 'high vol']
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
w = 0.8 / len(ORDER)
for i, m in enumerate(ORDER):
    sub = cond[cond.agent == m].set_index('regime').reindex(buckets)
    x = np.arange(3) + (i - (len(ORDER) - 1) / 2) * w
    axes[0].bar(x, sub.sharpe, width=w * 0.9, color=P.color(m), label=P.label(m))
    axes[1].bar(x, sub.exposure * 100, width=w * 0.9, color=P.color(m))
for ax, t in zip(axes, ['Sharpe by volatility regime', 'Mean |position| by regime (%)']):
    ax.set_xticks(range(3), buckets); ax.set_title(t); ax.axhline(0, color=P.INK_3, lw=0.8)
    ax.grid(axis='x', visible=False)
fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=len(ORDER),
           bbox_to_anchor=(0.5, -0.06), fontsize=8.5)
P.save(fig, 'fig_vol_regimes', FIG_DIR)
plt.show()
""")

md(r"""
## 9 · Exposure over time
A strategy can look safe simply by not trading. Rolling 63-day mean |position|.
""")
code(r"""
fig, ax = plt.subplots(figsize=(12, 3.4))
ends = {}
for m in AGENTS:
    e = daily[m]['pos'].mean(axis=1).abs().rolling(63).mean() * 100
    ax.plot(e.index, e, color=P.color(m), lw=1.4, label=P.label(m))
    ends[m] = e.dropna().values
ax.set_ylabel('Mean |position| (% of capital)')
ax.set_ylim(bottom=0)
P.end_labels(ax, ends, daily[AGENTS[0]]['pos'].index[-1])
P.save(fig, 'fig_exposure', FIG_DIR)
plt.show()
""")

md(r"""
## 10 · Leakage audit: v3 before vs after the Phase-1 fixes
Old numbers: `results/legacy/v3_hybrid_results.csv` (smoothed HMM, ~54 % of each
test window, CAGR/vol Sharpe). New: leak-free pipeline, seed average. The
metric definitions differ slightly, so compare the overall level, not
individual splits.
""")
code(r"""
legacy_path = os.path.join(ROOT, 'results', 'legacy', 'v3_hybrid_results.csv')
if 'v3_naive' in daily and os.path.exists(legacy_path):
    old = pd.read_csv(legacy_path).set_index('split').sharpe
    new = splits[splits.agent == 'v3_naive'].groupby('split').sharpe.mean()
    j = old.index.intersection(new.index)
    fig, ax = plt.subplots(figsize=(13, 3.4))
    ax.bar(np.arange(len(j)) - 0.2, old.loc[j], width=0.38, color=P.INK_3, label='Pre-fix (reported)')
    ax.bar(np.arange(len(j)) + 0.2, new.loc[j], width=0.38, color=P.color('v3_naive'), label='Leak-free')
    ax.axhline(0, color=P.INK_3, lw=0.8)
    ax.set_xticks(range(len(j)), [str(s) for s in j]); ax.set_xlabel('Split')
    ax.set_ylabel('Sharpe'); ax.legend(loc='upper left', ncol=2); ax.grid(axis='x', visible=False)
    ax.set_title(f'v3 hybrid: mean split Sharpe {old.loc[j].mean():+.2f} → {new.loc[j].mean():+.2f}')
    P.save(fig, 'fig_leakage_audit', FIG_DIR)
    plt.show()
""")

md(r"""
## 11 · The forecast-skill gap
Correlation between the ensemble forecast and the next-day return, on the
training window (in-sample forecasts, which is what PPO learns from) and on
the test window (what PPO trades on). This gap is the motivation for the
skill-calibrated training of Phase 3.
""")
code(r"""
if {'ens_corr_train', 'ens_corr_test'} <= set(splits.columns):
    g = splits[splits.agent == 'v3_naive'].groupby('split')[['ens_corr_train', 'ens_corr_test']].mean()
    fig, ax = plt.subplots(figsize=(13, 3.4))
    for s_, r in g.iterrows():
        ax.plot([s_, s_], [r.ens_corr_test, r.ens_corr_train], color=P.GRID, lw=2, zorder=1)
    ax.plot(g.index, g.ens_corr_train, 'o', color=P.INK_2, ms=6, label='Train (in-sample)')
    ax.plot(g.index, g.ens_corr_test, 'o', color=P.color('v3_naive'), ms=6, label='Test (out-of-sample)')
    ax.axhline(0, color=P.INK_3, lw=0.8)
    ax.set_xlabel('Split'); ax.set_ylabel('corr(μ̂ₜ, rₜ₊₁)')
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.legend(loc='upper left', bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title(f'Ensemble forecast skill: train {g.ens_corr_train.mean():.2f} vs test {g.ens_corr_test.mean():.2f}')
    P.save(fig, 'fig_skill_gap', FIG_DIR)
    plt.show()
""")

md(r"""
## 12 · Robustness summary
Headline Sharpe with and without split 3, per-seed dispersion, and the share
of 6-month windows with a positive Sharpe.
""")
code(r"""
rob = pd.DataFrame({
    'Sharpe (all)': summary['sharpe'],
    'Sharpe (ex split 3)': summary_ex3['sharpe'],
    'Seed mean': summary['sharpe_seed_mean'],
    'Seed SD': summary['sharpe_seed_sd'],
    'Seeds': summary['n_seeds'],
    '% windows SR>0': splits.groupby('agent').apply(lambda d: (d.groupby('split').sharpe.mean() > 0).mean()),
}).reindex(ORDER).rename(index=P.label)
rob.to_csv(os.path.join(TAB_DIR, 'robustness.csv'))
rob.style.format({'% windows SR>0': '{:.0%}', 'Seeds': '{:.0f}'}, precision=2, na_rep='–')
""")

md("All figures are in `results/final/figures/` (PDF for LaTeX, PNG for slides); tables in `results/final/tables/` (CSV + LaTeX).")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": "3.13.3"}},
      "nbformat": 4, "nbformat_minor": 5}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", OUT, len(cells), "cells")
