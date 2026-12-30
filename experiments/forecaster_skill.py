"""
Per-forecaster skill: in-sample vs out-of-fold vs test rank IC.

Reads the forecasts cached by the Phase-3 runs (results/cache/oof/
split<NN>_seed<k>.npz) - nothing is refitted.  Alignment follows
src.skill._skill_diag: the forecast at the close of row t is scored against
the log return of row t+1.

    python experiments/forecaster_skill.py
writes results/final/tables/forecaster_skill.csv (one row per split×seed×model)
and prints the per-model summary.
"""
import io
import os
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_dataset                      # noqa: E402
from src.environment import WalkForwardEnvFactory      # noqa: E402
from src.pipelines import _Quiet                       # noqa: E402

NAMES = ["LSTM", "Transformer", "XGBoost", "CNN", "GARCH"]
CACHE = os.path.join(ROOT, "results", "cache", "oof")


def rank_ic(mu, y):
    if np.nanstd(mu) == 0:
        return np.nan, float(np.mean(np.sign(mu) == np.sign(y)))
    ok = np.isfinite(mu) & np.isfinite(y) & (mu != 0) & (y != 0)
    if ok.sum() <= 10:
        return np.nan, np.nan
    return float(spearmanr(mu[ok], y[ok])[0]), float(np.mean(np.sign(mu[ok]) == np.sign(y[ok])))


def main():
    df, features, splits = load_dataset(ROOT)
    with open(os.path.join(ROOT, "configs", "best_env_config.yaml")) as f:
        env_cfg = yaml.safe_load(f)
    factory = WalkForwardEnvFactory(df, features, splits, env_cfg)
    rows = []
    for fn in sorted(os.listdir(CACHE)):
        split, seed = int(fn[5:7]), int(fn.split("seed")[1][:-4])
        with _Quiet(io.StringIO()):
            base_train, base_test, _ = factory.get_split(split - 1)
        z = np.load(os.path.join(CACHE, fn))
        o = int(z["oof_start"])
        y_tr = base_train.df["log_return"].values.astype(float)
        y_te = base_test.df["log_return"].values.astype(float)
        L = base_test.lookback
        for k, name in enumerate(NAMES):
            r = {"split": split, "seed": seed, "model": name}
            r["ic_is"], r["hit_is"] = rank_ic(z["is_mus"][o:-1, k], y_tr[o + 1:])
            r["ic_oof"], r["hit_oof"] = rank_ic(z["oof_mus"][o:-1, k], y_tr[o + 1:])
            r["ic_test"], r["hit_test"] = rank_ic(z["te_mus"][L:-1, k], y_te[L + 1:])
            if name == "GARCH":
                # μ is the constant training-mean return (GARCH forecasts σ only):
                # a rank IC is undefined in-sample/test and an artefact of the
                # four fold constants out-of-fold.
                r["ic_is"] = r["ic_oof"] = r["ic_test"] = np.nan
            rows.append(r)
    out = pd.DataFrame(rows)
    path = os.path.join(ROOT, "results", "final", "tables", "forecaster_skill.csv")
    out.to_csv(path, index=False)

    # Per model: mean over seeds within a split, then mean / t-stat across splits.
    g = out.groupby(["model", "split"]).mean(numeric_only=True).drop(columns="seed")
    summ = []
    for name in NAMES:
        d = g.loc[name]
        row = {"model": name, "splits": len(d)}
        for c in ("ic_is", "ic_oof", "ic_test"):
            row[c] = d[c].mean()
            row[c + "_t"] = d[c].mean() / d[c].std(ddof=1) * np.sqrt(len(d))
        row["hit_oof"], row["hit_test"] = d.hit_oof.mean(), d.hit_test.mean()
        summ.append(row)
    summ = pd.DataFrame(summ).set_index("model")
    summ.to_csv(path.replace(".csv", "_summary.csv"))
    pd.set_option("display.width", 200)
    print(summ.round(3))


if __name__ == "__main__":
    main()
