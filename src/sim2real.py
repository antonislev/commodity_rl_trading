"""
Sim-to-real carry agent.

An RL agent is trained ONLY on synthetic WTI markets and evaluated once,
zero-shot, on 28 years of real data it has never seen (configs/sim2real.yaml).

Why: 15 years of one commodity is far too little data for RL (the walk-forward
agents overfit, and the forecasters have no out-of-sample skill), while the
term-structure carry premium is a documented, long-lived feature of commodity
futures.  A randomised simulator gives the agent millions of years of markets
in which a carry premium may be strong, absent or reversed, so it has to learn
*when and how much* to trust carry rather than memorise one history
(domain randomisation, Tobin et al. 2017; trained-on-simulation policies as in
deep hedging, Buehler et al. 2019).

Pieces
------
real_market        investable front-month returns + curve from EIA contracts 1-4
obs_features       the agent's observation, computed identically on real and
                   synthetic paths (all causal: rolling windows ending at t)
CarryMarketGenerator
                   3-regime switching model of (return, carry, slope), fitted on
                   the calibration window only; every episode draws a new world
SynthCarryEnv      gymnasium env on generated paths
run_policy_on_real deterministic replay of a frozen policy on real data
rule_positions     buy & hold / carry rule / TSMOM with identical accounting
"""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, Optional

import gymnasium as gym
import numpy as np
import pandas as pd
import yaml

ANN = 252
OBS_NAMES = ["carry", "slope", "carry_chg_21d", "vol_21d", "vol_63d",
             "trend_252d", "ret_21d", "carry_z_252d", "carry_rule_sr_252d"]


def load_config(project_root: str) -> Dict[str, Any]:
    with open(os.path.join(project_root, "configs", "sim2real.yaml")) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Real data
# ─────────────────────────────────────────────────────────────────────────────

def real_market(project_root: str) -> pd.DataFrame:
    """
    Daily frame on the EIA trading calendar (1985-01-02 →):
      r       investable simple return of the front contract (rolled at expiry):
              F1_t/F1_{t-1}-1, or F1_t/F2_{t-1}-1 on the first day after expiry
      carry   12·ln(F1/F2)  (annualised; > 0 = backwardation)
      slope   4·ln(F1/F4)
      is_roll first trading day after a CL expiry
    A non-positive settle (2020-04-20) earns 0 and the move across it is booked
    on the next positive settle, as in src/data.py.
    """
    from src.data import cl_roll_days, load_eia_curve
    f = load_eia_curve(project_root).dropna()
    days = f.index
    is_roll = days.isin(cl_roll_days(days))
    pos = f.where(f > 0)
    f1, f2 = pos["F1"], pos["F2"]
    last_f1 = f1.ffill().shift(1)                       # last positive F1 before t
    last_f2 = f2.ffill().shift(1)
    r = np.where(is_roll, f1 / last_f2 - 1, f1 / last_f1 - 1)
    r = pd.Series(r, index=days).where(f1.notna(), 0.0).fillna(0.0)
    carry = (12 * np.log(f1 / f2)).ffill()
    slope = (4 * np.log(f1 / pos["F4"])).ffill()
    return pd.DataFrame({"r": r, "carry": carry, "slope": slope,
                         "is_roll": is_roll.astype(float)}, index=days)


# ─────────────────────────────────────────────────────────────────────────────
# Observation features (shared by real and synthetic paths)
# ─────────────────────────────────────────────────────────────────────────────

def obs_features(r: np.ndarray, carry: np.ndarray, slope: np.ndarray) -> np.ndarray:
    """
    (T, 9) matrix; row t uses data up to and including t only.  Fixed scale
    constants (not fitted on any data) and a ±5 clip.
    """
    lr = pd.Series(np.log1p(r))
    c, s = pd.Series(carry), pd.Series(slope)
    carry_rule = np.sign(c.shift(1)) * pd.Series(r)          # past carry-rule returns
    sr = carry_rule.rolling(252, min_periods=63).mean() / \
        carry_rule.rolling(252, min_periods=63).std() * np.sqrt(ANN)
    cz = (c - c.rolling(252, min_periods=63).mean()) / c.rolling(252, min_periods=63).std()
    X = np.column_stack([
        c / 0.3,
        s / 0.3,
        c.diff(21) / 0.3,
        lr.rolling(21, min_periods=10).std() * np.sqrt(ANN) / 0.4,
        lr.rolling(63, min_periods=21).std() * np.sqrt(ANN) / 0.4,
        lr.rolling(252, min_periods=63).sum() / 0.4,
        lr.rolling(21, min_periods=10).sum() / 0.15,
        cz / 2.0,
        sr / 1.0,
    ])
    return np.clip(np.nan_to_num(X, nan=0.0), -5, 5).astype(np.float32)


def vol_scale(r: np.ndarray, target: float) -> np.ndarray:
    """Units of position per unit of action: min(1, target / σ̂_63d), causal.
    The agent acts in risk units, exactly like the vol-targeted rules."""
    lr = pd.Series(np.log1p(r))
    vol = (lr.rolling(63, min_periods=21).std() * np.sqrt(ANN)).clip(lower=0.05).fillna(0.40)
    return np.minimum(1.0, target / vol.values)


# ─────────────────────────────────────────────────────────────────────────────
# Generator
# ─────────────────────────────────────────────────────────────────────────────

class CarryMarketGenerator:
    """
    Regime k_t follows a Markov chain.  Given the regime:
      carry   c_t = L_t + ½(c̄_k − c̄) + σn_k ξ_t,  L_t = c̄ + φ (L_{t-1} − c̄) + σL e_t
              (persistent latent level + regime-dependent transient noise)
      slope   s_t = g0_k + g1_k c_t + σs_k η_t
      return  r_t = μ_t + σr_k u_t + J_t,   μ_t = drift + β · c_{t-1} / 252
    (u, e) are correlated (ρ_k) Student-t shocks; J_t compound-Poisson jumps.
    Per-regime parameters come from the calibration window; the premium β and
    the other world parameters are drawn per episode (domain randomisation).
    """

    def __init__(self, params: Dict[str, Any], rand: Dict[str, Any]):
        self.p = params
        self.rand = rand

    # ── fitting ──────────────────────────────────────────────────────────────
    @classmethod
    def fit(cls, real: pd.DataFrame, cfg: Dict[str, Any]) -> "CarryMarketGenerator":
        from hmmlearn.hmm import GaussianHMM
        g = cfg["generator"]
        cal = real.loc[cfg["calibration"]["start"]:cfg["calibration"]["end"]]
        lr = np.log1p(cal["r"].values)
        c, s = cal["carry"].values, cal["slope"].values
        dc = np.diff(c, prepend=c[0])
        X = np.column_stack([lr / lr.std(), dc / dc.std()])
        hmm = GaussianHMM(n_components=g["n_regimes"], covariance_type="full",
                          n_iter=500, random_state=g["hmm_seed"]).fit(X)
        z = hmm.predict(X)
        # order regimes by return volatility (0 = calm … K-1 = turbulent)
        vols = np.array([lr[z == k].std() for k in range(g["n_regimes"])])
        order = np.argsort(vols)
        remap = np.empty_like(order); remap[order] = np.arange(len(order))
        z = remap[z]
        P = hmm.transmat_[np.ix_(order, order)]

        # pooled premium estimate (reported only; the simulator randomises β)
        beta_hat = float(np.polyfit(c[:-1] / ANN, cal["r"].values[1:], 1)[0])
        # Carry = persistent latent level L_t (AR(1)) + transient noise n_t.
        # Autocovariances of the demeaned carry: γ_h = φ^h·var(L) for h ≥ 1, so
        # φ = (γ21/γ1)^(1/20) (short lags are dominated by the transient noise).
        cd = c - c.mean()
        g1_ = np.mean(cd[1:] * cd[:-1])
        g21 = np.mean(cd[21:] * cd[:-21])
        phi = float(np.clip((max(g21, 1e-12) / g1_) ** (1 / 20), 0.95, 0.999))
        var_L = g1_ / phi
        var_n = max(float(cd.var()) - var_L, 1e-8)
        sd_dc_all = float(np.std(np.diff(c)))
        reg = []
        for k in range(g["n_regimes"]):
            idx = np.flatnonzero(z[1:] == k) + 1               # t with regime k, t-1 exists
            dck = c[idx] - c[idx - 1]
            u = cal["r"].values[idx] - beta_hat * c[idx - 1] / ANN
            u = u - u.mean()
            g1, g0 = np.polyfit(c[idx], s[idx], 1)
            eta = s[idx] - (g0 + g1 * c[idx])
            reg.append({
                "carry_mean": float(np.mean(c[idx])),
                "carry_noise_sd": float(np.sqrt(var_n) * np.std(dck) / sd_dc_all),
                "ret_sd": float(u.std()), "rho": float(np.corrcoef(u, dck)[0, 1]),
                "slope_g0": float(g0), "slope_g1": float(g1), "slope_sd": float(eta.std()),
                "excess_kurtosis": float(pd.Series(u).kurt()), "share": float(np.mean(z == k)),
            })
        latent = {"phi": phi, "sd_innov": float(np.sqrt(var_L * (1 - phi ** 2))),
                  "mean": float(c.mean()), "sd_level": float(np.sqrt(var_L))}
        params = {"transmat": P.tolist(), "regimes": reg, "latent_carry": latent,
                  "beta_hat_calibration": beta_hat,
                  "calibration": cfg["calibration"], "c0": float(c[-1])}
        return cls(params, g["randomisation"])

    # ── sampling ─────────────────────────────────────────────────────────────
    def sample_world(self, rng: np.random.Generator) -> Dict[str, Any]:
        R = self.rand
        u = lambda lo_hi: float(rng.uniform(*lo_hi))
        beta = 0.0 if rng.random() < R["premium_zero_prob"] else u(R["premium_beta"])
        return {"beta": beta, "drift": u(R["drift_ann"]) / ANN, "vol_mult": u(R["vol_mult"]),
                "dof": u(R["t_dof"]), "dur_mult": u(R["duration_mult"]),
                "carry_shift": u(R["carry_mean_shift"]), "carry_vol_mult": u(R["carry_vol_mult"]),
                "jump_rate": u(R["jump_rate_ann"]) / ANN, "cost_mult": u(R["cost_mult"])}

    def _transmat(self, dur_mult: float) -> np.ndarray:
        P = np.array(self.p["transmat"])
        d = np.clip(np.diag(P), 1e-6, 1 - 1e-6)
        stay = 1 - (1 - d) / dur_mult                   # expected duration × dur_mult
        stay = np.clip(stay, 0.0, 0.9995)
        off = P - np.diag(np.diag(P))
        off = off / np.maximum(off.sum(1, keepdims=True), 1e-12) * (1 - stay)[:, None]
        return off + np.diag(stay)

    def sample_path(self, T: int, world: Dict[str, Any], rng: np.random.Generator) -> Dict[str, np.ndarray]:
        reg = self.p["regimes"]
        K = len(reg)
        P = self._transmat(world["dur_mult"])
        nu = world["dof"]
        t_scale = np.sqrt((nu - 2) / nu)                # unit-variance Student-t
        k = rng.choice(K, p=np.array([q["share"] for q in reg]))
        lat = self.p["latent_carry"]
        phi, sdL = lat["phi"], lat["sd_innov"] * world["carry_vol_mult"]
        m_c = lat["mean"] + world["carry_shift"]
        L = m_c + lat["sd_level"] * world["carry_vol_mult"] * rng.standard_normal()
        c_prev = L
        r = np.empty(T); c = np.empty(T); s = np.empty(T)
        mu = np.empty(T); var = np.empty(T); z = np.empty(T, dtype=int)
        jvar = world["jump_rate"] * (self.rand["jump_sd"] ** 2 + self.rand["jump_mean"] ** 2)
        jmean = world["jump_rate"] * self.rand["jump_mean"]
        for t in range(T):
            if t:
                k = rng.choice(K, p=P[k])
            q = reg[k]
            e1, e2 = rng.standard_t(nu, 2) * t_scale
            L = m_c + phi * (L - m_c) + sdL * e1
            ct = L + (q["carry_mean"] - lat["mean"]) * 0.5 \
                + q["carry_noise_sd"] * world["carry_vol_mult"] * rng.standard_t(nu) * t_scale
            e_r = q["rho"] * e1 + np.sqrt(max(1 - q["rho"] ** 2, 0)) * e2
            sd_r = q["ret_sd"] * world["vol_mult"]
            m = world["drift"] + world["beta"] * c_prev / ANN
            jump = rng.normal(self.rand["jump_mean"], self.rand["jump_sd"]) \
                if rng.random() < world["jump_rate"] else 0.0
            r[t] = max(m + sd_r * e_r + jump, -0.95)
            mu[t] = m + jmean                            # E[r_t | info at t-1, world]
            var[t] = sd_r ** 2 + jvar
            c[t] = ct
            s[t] = q["slope_g0"] + q["slope_g1"] * ct + q["slope_sd"] * rng.standard_normal()
            z[t] = k
            c_prev = ct
        return {"r": r, "carry": c, "slope": s, "mu": mu, "var": var, "regime": z}

    def to_dict(self) -> Dict[str, Any]:
        return {"params": self.p, "randomisation": self.rand}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CarryMarketGenerator":
        return cls(d["params"], d["randomisation"])


# ─────────────────────────────────────────────────────────────────────────────
# Environment
# ─────────────────────────────────────────────────────────────────────────────

class SynthCarryEnv(gym.Env):
    """
    One episode = one freshly drawn world and path.  At the close of day t the
    agent sees obs_features up to t and its current position, picks an action
    a in [-1, 1] in risk units (target position = a · min(1, 10 % / σ̂_63d),
    as for the vol-targeted rules; a = sign(carry) IS the carry rule), the
    position moves at most ``position_change_limit``, and it earns
    pos · r_{t+1} − costs.  Reward = 100·(pos·μ − γ/2·pos²·(σ²+μ²) − costs),
    the expected mean-variance utility of that P&L under the simulator's true
    conditional moments (an unbiased, low-variance version of the realised
    utility; the policy only sees observable features).
    """
    metadata = {"render_modes": []}

    def __init__(self, gen: CarryMarketGenerator, cfg: Dict[str, Any], seed: int = 0):
        super().__init__()
        self.gen, self.cfg = gen, cfg
        self.e = cfg["env"]
        g = cfg["generator"]
        self.warm, self.T = g["warmup_days"], g["episode_days"]
        self.roll_every = g["roll_every"]
        self.rng = np.random.default_rng(seed)
        self.observation_space = gym.spaces.Box(-5, 5, (len(OBS_NAMES) + 1,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (1,), np.float32)

    def reset(self, seed: Optional[int] = None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.world = self.gen.sample_world(self.rng)
        self.path = self.gen.sample_path(self.warm + self.T + 1, self.world, self.rng)
        self.X = obs_features(self.path["r"], self.path["carry"], self.path["slope"])
        self.k = vol_scale(self.path["r"], self.e["vol_target"])
        self.t = self.warm
        self.pos = 0.0
        return self._obs(), {}

    def _obs(self):
        return np.append(self.X[self.t], self.pos).astype(np.float32)

    def step(self, action):
        target = float(np.clip(action[0], -1, 1)) * self.k[self.t]   # risk units → position
        lim = self.e["position_change_limit"]
        new = self.pos + float(np.clip(target - self.pos, -lim, lim))
        cost = abs(new - self.pos) * self.e["cost_per_unit"] * self.world["cost_mult"]
        nxt = self.t + 1
        if nxt % self.roll_every == 0:
            cost += abs(new) * self.e["roll_cost"]
        mu, var, r = self.path["mu"][nxt], self.path["var"][nxt], self.path["r"][nxt]
        gam = self.e["risk_aversion"]
        reward = 100.0 * (new * mu - 0.5 * gam * new ** 2 * (var + mu ** 2) - cost)
        pnl = new * r - cost
        self.pos, self.t = new, nxt
        done = self.t >= self.warm + self.T
        return self._obs(), float(reward), done, False, {"pnl": pnl}


# ─────────────────────────────────────────────────────────────────────────────
# Real-data replay and rules (identical accounting)
# ─────────────────────────────────────────────────────────────────────────────

def _replay(real: pd.DataFrame, decide: Callable[[int, float], float], cfg: Dict[str, Any],
            start: str, end: str) -> pd.DataFrame:
    """Decision at the close of day t (data ≤ t) earns r_{t+1}.  Decisions start
    at the first day ≥ start; the position held from the first test day on is
    therefore set by the previous close (it ramps from 0 like the main env)."""
    e = cfg["env"]
    idx = real.index
    i0 = int(idx.searchsorted(pd.Timestamp(start))) - 1
    i1 = int(idx.searchsorted(pd.Timestamp(end), side="right")) - 1
    r, roll = real["r"].values, real["is_roll"].values
    pos, rows = 0.0, []
    for t in range(i0, i1):
        target = float(np.clip(decide(t, pos), -1, 1))
        new = pos + float(np.clip(target - pos, -e["position_change_limit"], e["position_change_limit"]))
        cost = abs(new - pos) * e["cost_per_unit"] + (abs(new) * e["roll_cost"] if roll[t + 1] else 0.0)
        rows.append((idx[t + 1], new, r[t + 1], new * r[t + 1] - cost))
        pos = new
    return pd.DataFrame(rows, columns=["date", "position", "market_ret", "port_ret"]).set_index("date")


def run_policy_on_real(model, real: pd.DataFrame, cfg, start: str, end: str) -> pd.DataFrame:
    X = obs_features(real["r"].values, real["carry"].values, real["slope"].values)

    k = vol_scale(real["r"].values, cfg["env"]["vol_target"])

    def decide(t, pos):
        a, _ = model.predict(np.append(X[t], pos).astype(np.float32), deterministic=True)
        return float(np.clip(np.asarray(a).ravel()[0], -1, 1)) * k[t]
    return _replay(real, decide, cfg, start, end)


def run_rule_on_real(name: str, real: pd.DataFrame, cfg, start: str, end: str) -> pd.DataFrame:
    lr = np.log1p(real["r"])
    k = vol_scale(real["r"].values, cfg["env"]["vol_target"])
    trend = lr.rolling(252, min_periods=126).sum().values
    carry = real["carry"].values
    rules = {
        "buy_hold": lambda t, p: 1.0,
        "carry_rule": lambda t, p: np.sign(carry[t]) * k[t],
        "tsmom_12m": lambda t, p: (np.sign(trend[t]) if np.isfinite(trend[t]) else 0.0) * k[t],
    }
    return _replay(real, rules[name], cfg, start, end)
