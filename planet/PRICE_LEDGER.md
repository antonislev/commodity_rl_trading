# Planet agent (crude): price ledger

The planet must not learn from price patterns. Every use of a market price
outside the evaluation and trading modules is listed here.

| Where | Price used | Purpose | Limit |
|---|---|---|---|
| `src/planet/model.py`, `calibrate.py` | **none** | Planet dynamics and ABC calibration use EIA weekly stocks only | – |
| Normal price | none | Isoelastic demand: price normalised to 1, so spreads ln(P_i/P_j) need no reference price | – |
| Holding cost `h0`, `h1` | none (prior ranges in config) | Fraction of price per week, from interest + typical storage fees | Prior, not fitted to prices |
| `src/planet/signal.py: add_gap` | Market spreads (EIA F2..F4) | Risk premium = 0.5 × expanding mean of past gaps; residual variance = trailing 104-week variance of past gaps | Past data only (shifted one week). Warm-up from 2004 uses 2004–2008 market spreads, which lie in the calibration period. |
| `src/planet/signal.py: market_panel` | EIA F1..F4 | Evaluation target (4-week tracked spread change) and controls B2–B4 | Evaluation only |
| `src/planet/data.py: front_delivery_month` | Trading calendar only | Delivery month of each contract | No prices |
