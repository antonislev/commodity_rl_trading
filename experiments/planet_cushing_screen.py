"""Trial 7: screen before a Cushing-node planet. Gate A regression (same controls,
same bootstrap, same pass rule) with the raw Cushing seasonal stock deviation as the
signal instead of the planet gap. Pre-registered direction: positive coefficient on
-cushing_dev (low Cushing stocks -> tracked spreads rise). Development years only."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.planet import gate_a_table, ROOT, OUT
from src.planet.data import load_planet_config
from src.stocks import stock_features

cfg = load_planet_config(ROOT)
df = pd.read_csv(os.path.join(OUT, "signal_panel.csv"), index_col=0, parse_dates=True)
cush = stock_features(ROOT, df.index)["cushing_dev"]
for k in ("2_3", "3_4"):
    df[f"cush_{k}"] = cush            # signal = -cush (gate_a_table negates)
dev = df.loc[cfg["periods"]["development"][0]:cfg["periods"]["development"][1]]
res = gate_a_table(dev, cfg, signal_col="cush")
g = cfg["gates"]["A"]
res["passed"] = bool(res["t_boot"] >= g["min_t"] and res["positive_years"] >= g["min_positive_years"])
json.dump(res, open(os.path.join(OUT, "screen_cushing.json"), "w"), indent=1, default=float)
print(f"SCREEN (Cushing dev)  coef on -cush = {res['coef']:+.5f}  boot t = {res['t_boot']:+.2f}  OLS t {res['t_ols']:+.2f}  n={res['n_obs']}")
print("  by year:", {y: round(v, 4) for y, v in res["years"].items()}, f"-> positive {res['positive_years']}/10")
print("  ->", "PASS" if res["passed"] else "FAIL")
