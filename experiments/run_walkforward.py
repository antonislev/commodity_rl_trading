"""
Parallel walk-forward runner.

Each (agent, seed, split) is an independent job; results are written to
results/final/<agent>/seed<seed>/split<NN>.json and existing files are
skipped, so an interrupted run resumes where it stopped.

Examples
--------
  # quick smoke test: one split, 2 % of the PPO budget
  python experiments/run_walkforward.py --agents std_ppo v3_naive --splits 16 --timestep-scale 0.02

  # full leak-free baselines, 3 seeds, 7 parallel workers
  python experiments/run_walkforward.py --agents buy_hold momentum vol_momentum std_ppo v3_naive kelly_rule --seeds 0 1 2 --workers 7

  # Phase 3: skill-calibrated agents (share cached OOF forecasts)
  python experiments/run_walkforward.py --agents oof_ppo skill_ppo skill_sac --seeds 0 1 2 --workers 7
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def _job(agent, split_idx, seed, out_path, timestep_scale, device):
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, PROJECT_ROOT)
    from src.pipelines import run_job
    rec = run_job(agent, split_idx, seed, PROJECT_ROOT, timestep_scale, device)
    if rec is None:
        rec = {"agent": agent, "split": split_idx + 1, "seed": seed, "skipped": True}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, out_path)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--splits", nargs="+", type=int, default=None,
                    help="1-based split numbers (default: all)")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--timestep-scale", type=float, default=1.0)
    ap.add_argument("--device", default="cpu", help="device for forecaster nets")
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "results", "final"))
    args = ap.parse_args()

    with open(os.path.join(PROJECT_ROOT, "data", "features", "walkforward_splits.json")) as f:
        n_splits = len(json.load(f))
    splits = [s - 1 for s in args.splits] if args.splits else list(range(n_splits))

    jobs = []
    for agent in args.agents:
        for seed in args.seeds:
            for s in splits:
                out = os.path.join(args.out, agent, f"seed{seed}", f"split{s + 1:02d}.json")
                if not os.path.exists(out):
                    jobs.append((agent, s, seed, out))
    # Rule baselines first (seconds), then seed by seed so an interrupted night
    # still leaves complete seeds; within a seed, agent by agent (Phase 3 agents
    # share cached OOF forecasts per split/seed, so the first agent fills the
    # cache before the others need it), long jobs (late splits) first.
    rules = ("buy_hold", "momentum", "vol_momentum", "tsmom_12m", "bh_voltarget")
    order = {a: i for i, a in enumerate(args.agents)}
    jobs.sort(key=lambda j: (j[0] not in rules, j[2], order[j[0]], -j[1]))
    print(f"{len(jobs)} jobs, {args.workers} workers", flush=True)

    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_job, a, s, sd, o, args.timestep_scale, args.device): (a, s, sd)
                for a, s, sd, o in jobs}
        for fut in as_completed(futs):
            a, s, sd = futs[fut]
            done += 1
            try:
                rec = fut.result()
                if rec.get("skipped"):
                    msg = "skipped"
                else:
                    m = rec["metrics"]
                    msg = (f"Sharpe={m['sharpe']:+.2f}  MaxDD={m['max_drawdown']:+.3f}  "
                           f"|pos|={m.get('mean_abs_position', 0):.2f}  {rec['seconds']:.0f}s")
            except Exception as e:  # keep the pool going; report at the end
                msg = f"FAILED: {type(e).__name__}: {e}"
            print(f"[{done}/{len(jobs)}  {(time.time()-t0)/60:5.1f}m] {a:<13s} seed{sd} split{s+1:02d}  {msg}",
                  flush=True)


if __name__ == "__main__":
    main()
