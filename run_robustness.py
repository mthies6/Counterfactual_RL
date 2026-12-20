"""Robustness study for counterfactual SARSA(lambda).

Runs three experiments and saves every run's summary to results/:

  1. main    50 seeds x {standard, counterfactual, random-action control}
             at the notebook's settings. Is the gain real, or one lucky seed?
             Is it the *second-best* choice that matters, or just extra trace?
  2. weight  30 seeds x CF_WEIGHT in [0 .. 2] for counterfactual and control.
             Does the effect grow with the weight (a dose-response)?
  3. grid    20 seeds x alpha x lambda x epsilon for standard vs counterfactual.
             Does the gain hold up away from one hand-picked setting?

Usage:  python run_robustness.py          (parallel over all CPU cores)
Then:   python analyze_robustness.py
"""

import itertools
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import cf_sarsa

OUT = "results"
WINDOW = 500          # "end of training" = the last 500 episodes
CURVE_EVERY = 10      # keep every 10th point of the RMSE curve (main study only)

_env = None


def _init():
    global _env
    _env = cf_sarsa.Env()


def _run(job):
    study, seed, mode, params = job
    r = cf_sarsa.run_experiment(_env, seed, cf_mode=mode, **params)
    last = slice(-WINDOW, None)
    row = dict(study=study, seed=seed, mode=mode, **params,
               steps_last500=float(r["steps"][last].mean()),
               timeout_rate_last500=float((r["goal"][last] == 0).mean()),
               big_goal_rate_last500=float((r["goal"][last] == 2).mean()),
               reward_last500=float(r["reward"][last].mean()),
               final_rmse=r["final_rmse"],
               final_mean_abs_err=r["final_mean_abs_err"],
               policy_agreement=r["policy_agreement"],
               policy_stable_at=(np.nan if r["policy_stable_at"] is None
                                 else r["policy_stable_at"]))
    curve = r["rmse"][::CURVE_EVERY] if study == "main" else None
    return row, curve


def jobs():
    d = cf_sarsa.DEFAULTS
    base = dict(alpha=d["alpha"], lam=d["lam"], epsilon=d["epsilon"],
                cf_weight=d["cf_weight"])

    for seed in range(1000, 1050):
        for mode in ["none", "second_best", "random"]:
            yield "main", seed, mode, base

    for seed in range(2000, 2030):
        for w in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]:
            for mode in ["second_best", "random"]:
                yield "weight", seed, mode, {**base, "cf_weight": w}

    for seed in range(3000, 3020):
        for a, l, e in itertools.product([0.1, 0.3, 0.5], [0.5, 0.7, 0.9],
                                         [0.1, 0.2, 0.4]):
            for mode in ["none", "second_best"]:
                yield "grid", seed, mode, {**base, "alpha": a, "lam": l, "epsilon": e}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    all_jobs = list(jobs())
    print(f"{len(all_jobs)} runs")
    rows, curves = [], {}
    with Pool(initializer=_init) as pool:
        for k, (row, curve) in enumerate(pool.imap(_run, all_jobs, chunksize=4), 1):
            rows.append(row)
            if curve is not None:
                curves[f"{row['mode']}_{row['seed']}"] = curve
            if k % 200 == 0 or k == len(all_jobs):
                print(f"  {k}/{len(all_jobs)}", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/runs.csv", index=False)
    np.savez_compressed(f"{OUT}/main_rmse_curves.npz", **curves)
    print(f"saved {OUT}/runs.csv and {OUT}/main_rmse_curves.npz")
