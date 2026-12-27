"""Builds 11_data_and_method_figures.ipynb (data + methodology chapter figures)."""
import json, sys, uuid

OUT = sys.argv[1]
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {},
                               "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# 11 — Data & Methodology Figures

Thesis figures for the data and methodology chapters, built from the saved
dataset (no re-download, no training). Output: `results/final/figures/`.

1. WTI price history with the walk-forward test windows and crisis episodes
2. Return distribution: fat tails vs. the normal distribution
3. Walk-forward design
4. Volatility clustering
5. Causal vs. smoothed HMM regime probabilities (the look-ahead problem)
6. Feature correlation structure
""")

code(r"""
import os, sys, io, contextlib, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
warnings.filterwarnings('ignore')

ROOT = os.path.abspath('.')
while not os.path.isdir(os.path.join(ROOT, 'src')):
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
from src import plotting as P
from src.data import load_dataset
from src.regime_hmm import RegimeHMM

FIG_DIR = os.path.join(ROOT, 'results', 'final', 'figures')
P.apply_style()
df, FEATURES, SPLITS = load_dataset(ROOT)
r = df['log_return']
CRISES = {
    'GFC':              ('2008-07-01', '2009-02-28'),
    '2014–16 crash':    ('2014-07-01', '2016-02-11'),
    'COVID':            ('2020-02-20', '2020-06-30'),
    'Ukraine war':      ('2022-02-24', '2022-12-31'),
}
EVAL = [s for s in SPLITS if (df.index < s['train_end']).sum() >= 756]
print(f'{len(df)} trading days {df.index[0].date()} → {df.index[-1].date()}; '
      f'{len(EVAL)} evaluated splits; excluded days: {df.attrs.get("excluded_days")}')
""")

md("## 1 · Price history and evaluation windows")
code(r"""
fig, ax = plt.subplots(figsize=(13, 4.2))
for i, s in enumerate(EVAL):
    if i % 2 == 0:
        ax.axvspan(s['test_start'], s['test_end'], color='#f0efec', lw=0, zorder=0)
ax.plot(df.index, df['close'], color=P.INK, lw=1.0, zorder=2)
for name, (a, b) in CRISES.items():
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color='#f6c9c4', alpha=0.55, lw=0, zorder=1)
    ax.text(pd.Timestamp(a), 1.01, name, transform=ax.get_xaxis_transform(), fontsize=8, color=P.INK_2)
neg = df['close'].idxmin()
ax.annotate(f'{neg.date()}: settle ${df.close.min():.2f}\n(move booked at next positive settle)',
            xy=(neg, df.close.min()), xytext=(25, 15), textcoords='offset points', fontsize=8,
            color=P.INK_2, arrowprops=dict(arrowstyle='-', color=P.INK_3, lw=0.6))
ax.set_ylabel('WTI front-month (USD/bbl)')
ax.set_title('WTI crude oil, 2006–2024 · grey bands: alternating 6-month test windows · red: crisis episodes',
             fontsize=10, pad=18)
ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
P.save(fig, 'fig_data_price', FIG_DIR)
plt.show()
""")

md("## 2 · Return distribution\nDaily log returns are strongly fat-tailed; Gaussian assumptions (and Sharpe-ratio SEs that rely on them) understate risk.")
code(r"""
x = r[r != 0].values
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
ax = axes[0]
bins = np.linspace(-0.15, 0.15, 121)
ax.hist(x, bins=bins, density=True, color=P.color('skill_ppo'), alpha=0.85, lw=0)
g = np.linspace(-0.15, 0.15, 400)
ax.plot(g, stats.norm.pdf(g, x.mean(), x.std()), color=P.INK, lw=1.2, label='Normal, same mean/sd')
ax.set_yscale('log'); ax.set_ylim(1e-2, None)
ax.set_xlabel('Daily log return'); ax.set_ylabel('Density (log scale)'); ax.legend(loc='upper left')
ax.set_title('Histogram vs normal')
ax = axes[1]
(osm, osr), (slope, icpt, _) = stats.probplot(x, dist='norm')
ax.plot(osm, osr, '.', color=P.color('skill_ppo'), ms=3)
ax.plot(osm, slope * osm + icpt, color=P.INK, lw=1.0)
ax.set_xlabel('Normal quantiles'); ax.set_ylabel('Empirical quantiles'); ax.set_title('Q–Q plot')
P.save(fig, 'fig_data_returns', FIG_DIR)
plt.show()
jb = stats.jarque_bera(x)
pd.Series({'days': len(x), 'ann. mean': x.mean() * 252, 'ann. vol': x.std() * np.sqrt(252),
           'skew': stats.skew(x), 'excess kurtosis': stats.kurtosis(x),
           'min': x.min(), 'max': x.max(), 'Jarque–Bera p': jb.pvalue}).to_frame('WTI').round(4)
""")

md("## 3 · Walk-forward design\nExpanding training window (grey) and 6-month test window (blue) per split; splits 1–2 are skipped (< 3 years of training data).")
code(r"""
fig, ax = plt.subplots(figsize=(12, 6.2))
for i, s in enumerate(SPLITS):
    y = len(SPLITS) - i
    used = s in EVAL
    tr0 = max(s['train_start'], df.index[0])
    ax.barh(y, (s['train_end'] - tr0).days, left=tr0, height=0.62,
            color='#d9d8d3' if used else '#efeeea', lw=0)
    ax.barh(y, (s['test_end'] - s['test_start']).days, left=s['test_start'], height=0.62,
            color=P.color('skill_ppo') if used else '#cde2fb', lw=0)
ax.set_yticks([len(SPLITS) - i for i in range(0, len(SPLITS), 4)],
              [f'split {i + 1}' for i in range(0, len(SPLITS), 4)])
ax.xaxis_date(); ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.grid(axis='y', visible=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color='#d9d8d3', label='training (expanding)'),
                   Patch(color=P.color('skill_ppo'), label='test (6 months)'),
                   Patch(color='#cde2fb', label='skipped (< 3 y training)')], loc='upper right')
P.save(fig, 'fig_method_walkforward', FIG_DIR)
plt.show()
""")

md("## 4 · Volatility clustering\n21-day realised volatility (annualised); calm and turbulent periods persist, which motivates regime-aware sizing.")
code(r"""
vol = r.rolling(21).std() * np.sqrt(252) * 100
fig, ax = plt.subplots(figsize=(13, 3.4))
ax.fill_between(vol.index, 0, vol, color=P.color('skill_ppo'), alpha=0.25, lw=0)
ax.plot(vol.index, vol, color=P.color('skill_ppo'), lw=0.9)
ax.set_ylabel('Realised vol, 21d (%)'); ax.set_ylim(bottom=0)
ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
P.save(fig, 'fig_data_volatility', FIG_DIR)
plt.show()
""")

md(r"""
## 5 · Causal vs. smoothed regime probabilities
HMM fitted on split 3's training window (2005–2008), then applied to the
2009 H1 test window. *Smoothed* probabilities (forward–backward, hmmlearn's
default `predict_proba`) use the whole test window, including the future;
*filtered* probabilities use only data up to each day. The gap is look-ahead
that a backtest must not use. The original pipeline used smoothed
probabilities computed on the test window alone; the fixed pipeline filters
with the training history as context.
""")
code(r"""
s = SPLITS[2]
tr = df[(df.index >= s['train_start']) & (df.index < s['train_end'])]
te = df[(df.index >= s['test_start']) & (df.index < s['test_end'])]
with contextlib.redirect_stdout(io.StringIO()):
    hmm = RegimeHMM(n_states=3, random_state=42).fit(tr)
vol_state = int(np.argmax(hmm.regime_means()[:, 1]))          # highest-volatility state
smooth = hmm.predict_proba(te, causal=False)[:, vol_state]
filt_cold = hmm.predict_proba(te, causal=True)[:, vol_state]
filt = hmm.predict_proba(te, causal=True, context=tr)[:, vol_state]
fig, ax = plt.subplots(figsize=(12, 3.6))
ax.plot(te.index, smooth, color=P.color('v3_naive'), lw=1.6, label='Smoothed — uses future data (original)')
ax.plot(te.index, filt, color=P.color('skill_ppo'), lw=2.4, label='Filtered with train history (fixed)', zorder=2)
ax.plot(te.index, filt_cold, color=P.INK, lw=1.0, label='Filtered, test window only', zorder=3)
ax.set_ylabel('P(high-volatility regime)'); ax.set_ylim(-0.03, 1.03)
ax.legend(loc='center', bbox_to_anchor=(0.6, 0.5))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
P.save(fig, 'fig_method_hmm_leakage', FIG_DIR)
plt.show()
print(f'mean |smoothed − filtered(cold)| = {np.abs(smooth - filt_cold).mean():.3f}; '
      f'regime label differs on {np.mean((smooth > .5) != (filt_cold > .5)):.0%} of days')
""")

md("## 6 · Feature correlation structure\n47 state features, hierarchically clustered; blocks of highly correlated features (price trend, volatility) are visible.")
code(r"""
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
C = df[FEATURES].corr(method='spearman').fillna(0).values
order = leaves_list(linkage(squareform(1 - np.abs(C), checks=False), 'average'))
Co = C[np.ix_(order, order)]
names = [FEATURES[i] for i in order]
fig, ax = plt.subplots(figsize=(10.5, 9))
im = ax.imshow(Co, cmap=P.DIVERGING.reversed(), vmin=-1, vmax=1)
ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6.5)
ax.set_yticks(range(len(names)), names, fontsize=6.5)
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.75, label='Spearman correlation')
P.save(fig, 'fig_data_feature_corr', FIG_DIR)
plt.show()
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": "3.13.3"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", OUT, len(cells), "cells")
