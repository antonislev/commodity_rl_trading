# Archive: development history

Superseded material, kept for traceability. Nothing here feeds the thesis results.

- `notebooks/03–08`: environment, ARA-PPO v1/v2, hyper-parameter search, hybrid regime
  ensemble. Their numbers predate the Phase-1 fixes and are invalid (see the top README).
- `src/ara_ppo_v2.py`, `src/callbacks_v2.py`: the v2 mixture-of-experts agent (used by NB06–07).
- `configs/`: configs used only by those notebooks.
- `results/legacy/`: pre-fix numbers; NB10 §10 compares v3 before/after.
- `results/prefix_roll/`: the full walk-forward run on the unadjusted CL=F series, before the
  roll fix (`experiments/roll_adjustment.py` reads it).

The archived notebooks import from their old locations and are not expected to run.
