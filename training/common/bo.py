"""Bayesian optimisation of hyperparameters with Optuna.

Every model file exposes `search_space(trial) -> dict`. This module runs the
study on the chronological validation set only (never the test set), prunes
weak trials early, stores the study in SQLite so it can be resumed, and writes
the best parameters to JSON. The final models are then retrained with those
parameters for each seed.

Sampler: "tpe" (Tree-structured Parzen Estimator, Optuna's default Bayesian
optimiser) or "gp" (Gaussian-process Bayesian optimisation, Optuna >= 3.6).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, Optional

import config as C


def make_sampler(kind: str, seed: int):
    import optuna
    if kind == "gp":
        return optuna.samplers.GPSampler(seed=seed)
    return optuna.samplers.TPESampler(seed=seed, multivariate=True)


def optimise(name: str, objective: Callable, out_dir: Path, n_trials: int = C.BO_TRIALS,
             sampler: str = C.BO_SAMPLER, seed: int = C.SEEDS[0], direction: str = "minimize",
             max_new: Optional[int] = None) -> Optional[Dict]:
    """Run (part of) the study. Returns the best params once the study is finished,
    or None if `max_new` trials were run and more remain (the runner then starts a
    fresh process to continue, which frees all memory between chunks).

    The budget counts completed and pruned trials only, so trials that crashed
    (e.g. out of memory) are re-run; at most 2 x n_trials attempts are made."""
    import optuna
    from common.utils import memory_gb
    out_dir.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=name, direction=direction,
        storage=f"sqlite:///{(out_dir / 'bo.sqlite3').as_posix()}", load_if_exists=True,
        sampler=make_sampler(sampler, seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3))
    TS = optuna.trial.TrialState
    counted = lambda: sum(t.state in (TS.COMPLETE, TS.PRUNED) for t in study.trials)
    cap = 2 * n_trials

    def remaining():
        return max(0, n_trials - counted()), max(0, cap - len(study.trials))

    left, attempts_left = remaining()
    if left and attempts_left:
        k = min(left, attempts_left, max_new or left)
        def report(study_, trial_):
            gb = memory_gb()
            if gb:
                print(f"[mem] {gb:.1f} GB in use after trial {trial_.number} ({trial_.state.name})", flush=True)
        study.optimize(objective, n_trials=k, gc_after_trial=True, catch=(Exception,), callbacks=[report])
    left, attempts_left = remaining()
    if left and attempts_left:
        return None                            # more to do in a fresh process
    if not any(t.state == TS.COMPLETE for t in study.trials):
        raise RuntimeError(f"{name}: no BO trial completed; see the trials table for errors")
    best = {"value": study.best_value, "params": study.best_params, "trials": len(study.trials),
            "completed_or_pruned": counted()}
    (out_dir / f"{name}_best.json").write_text(json.dumps(best, indent=1))
    study.trials_dataframe().to_csv(out_dir / f"{name}_trials.csv", index=False)
    return best


def load_best(name: str, out_dir: Path) -> Dict:
    p = out_dir / f"{name}_best.json"
    return json.loads(p.read_text())["params"] if p.exists() else {}
