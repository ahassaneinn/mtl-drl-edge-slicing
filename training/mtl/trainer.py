"""Generic trainer for every supervised model (MT-EUA backbones, SOTA single-task
models, single-task ablations and the novel model).

A model file only defines the backbone and its search space:

    NAME = "mt_gru"
    FLAT_INPUT = False            # True only for the DNN (last row only)
    SINGLE_TASK = False           # True for SOTA baselines (three separate models)
    def search_space(trial) -> dict
    def backbone(inputs, hp) -> tf.Tensor   # (batch, units) shared representation

The trainer adds the same three heads, the same losses, the same early stopping
on the chronological validation split, the same Bayesian optimisation budget and
the same logging for every model, so comparisons are like-for-like.
"""
from __future__ import annotations

import importlib
import time
from pathlib import Path
from typing import Dict

import numpy as np

import config as C
from common import bo, data, decision_eval, metrics, utils

TASKS = ("server", "len", "rtt")


# ---------------------------------------------------------------------------
# Model assembly
# ---------------------------------------------------------------------------
def _heads(rep, hp, n_servers, tasks):
    import tensorflow as tf
    h = tf.keras.layers.Dense(hp.get("head_units", 64), activation="gelu")(rep)
    h = tf.keras.layers.Dropout(hp.get("dropout", 0.2))(h)
    out = {}
    if "server" in tasks:
        out["server"] = tf.keras.layers.Dense(n_servers, activation="softmax", name="server")(h)
    if "len" in tasks:
        out["len"] = tf.keras.layers.Dense(1, name="len")(h)
    if "rtt" in tasks:
        out["rtt"] = tf.keras.layers.Dense(1, name="rtt")(h)
    return out


def build(mod, hp: Dict, input_shape, n_servers: int, tasks=TASKS):
    import tensorflow as tf
    from common.losses import custom_qos_loss
    inp = tf.keras.Input(shape=input_shape, name="input")
    outputs = _heads(mod.backbone(inp, hp), hp, n_servers, tasks)
    model = tf.keras.Model(inp, outputs, name=f"{mod.NAME}_{'_'.join(tasks)}")
    losses = {"server": "sparse_categorical_crossentropy",
              "len": custom_qos_loss(**C.CUSTOM_LOSS),
              "rtt": "mse"}
    weights = {"server": hp.get("w_server", 0.3), "len": 1.0, "rtt": hp.get("w_rtt", 0.5)}
    model.compile(optimizer=tf.keras.optimizers.Adam(hp.get("lr", 1e-3), clipnorm=1.0),
                  loss={t: losses[t] for t in tasks}, loss_weights={t: weights[t] for t in tasks})
    return model


def _targets(split, tasks):
    m = {"server": split["y_server"], "len": split["y_len"], "rtt": split["y_rtt"]}
    return {t: m[t] for t in tasks}


# ---------------------------------------------------------------------------
# Validation objective (scale-free, comparable across BO trials and models)
# ---------------------------------------------------------------------------
def val_objective(preds: Dict[str, np.ndarray], split, base: Dict[str, float]) -> float:
    """(1 - accuracy) + MSE_len / MSE_len(persistence) + MSE_rtt / MSE_rtt(persistence)."""
    obj = 0.0
    if "server" in preds:
        obj += 1.0 - float((preds["server"].argmax(1) == split["y_server"]).mean())
    if "len" in preds:
        obj += float(((preds["len"].ravel() - split["y_len"]) ** 2).mean()) / max(base["len_mse"], 1e-9)
    if "rtt" in preds:
        obj += float(((preds["rtt"].ravel() - split["y_rtt"]) ** 2).mean()) / max(base["rtt_mse"], 1e-9)
    return obj


def _as_dict(model, out):
    if isinstance(out, dict):
        return out
    if not isinstance(out, (list, tuple)):
        out = [out]
    return dict(zip(model.output_names, out))


def _subsample(split, n=50_000, seed=0):
    if len(split["X"]) <= n:
        return split
    idx = np.random.default_rng(seed).choice(len(split["X"]), n, replace=False)
    return {k: v[idx] for k, v in split.items()}


class _ObjectiveCallback:
    """Keras callback: reports the scale-free validation objective each epoch (for
    pruning) and keeps the best weights (early stopping on that objective)."""

    def __new__(cls, *a, **k):
        import tensorflow as tf

        class CB(tf.keras.callbacks.Callback):
            def __init__(self, val, base, patience, trial=None, log_path=None):
                super().__init__()
                self.val, self.base, self.patience = val, base, patience
                self.trial, self.log_path = trial, log_path
                self.best, self.best_w, self.wait = np.inf, None, 0

            def on_epoch_end(self, epoch, logs=None):
                preds = _as_dict(self.model, utils.predict_np(self.model, self.val["X"]))
                obj = val_objective(preds, self.val, self.base)
                if self.log_path:
                    utils.append_csv_row(self.log_path, {"epoch": epoch, "train_loss": logs.get("loss"),
                                                         "val_objective": obj})
                if obj < self.best - 1e-4:
                    self.best, self.best_w, self.wait = obj, self.model.get_weights(), 0
                else:
                    self.wait += 1
                    if self.wait >= self.patience:
                        self.model.stop_training = True
                if self.trial is not None:
                    import optuna
                    self.trial.report(obj, epoch)
                    if self.trial.should_prune():
                        raise optuna.TrialPruned()

            def on_train_end(self, logs=None):
                if self.best_w is not None:
                    self.model.set_weights(self.best_w)
        return CB(*a, **k)


def fit(model, ds, tasks, epochs, patience, trial=None, log_path=None, seed=0):
    val = _subsample(ds["val"], seed=seed)
    base = data.persistence_metrics(val)
    cb = _ObjectiveCallback(val, base, patience, trial, log_path)
    t0 = time.time()
    model.fit(ds["train"]["X"], _targets(ds["train"], tasks), epochs=epochs,
              batch_size=C.BATCH_SIZE, shuffle=True, verbose=2, callbacks=[cb])
    return cb.best, time.time() - t0


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def task_groups(mod, single_task: bool):
    """Multitask -> one model with all heads. Single-task -> one model per task."""
    tasks = getattr(mod, "TASKS", TASKS)
    return [(t,) for t in tasks] if (single_task or getattr(mod, "SINGLE_TASK", False)) else [tasks]


def bo_view(ds, fraction=C.BO_TRAIN_FRACTION, seed=0):
    """Same dataset with a random subset of TRAINING windows (val/test untouched)."""
    if fraction >= 1.0:
        return ds
    return {**ds, "train": _subsample(ds["train"], int(len(ds["train"]["X"]) * fraction), seed)}


def run_bo(model_name: str, ds, out_dir: Path, single_task: bool = False, n_trials=C.BO_TRIALS,
           max_new=None):
    mod = importlib.import_module(f"mtl.{model_name}")
    ds = bo_view(ds)
    tag = model_name + ("_st" if single_task else "")
    shape = ds["train"]["X"].shape[1:]

    def objective(trial):
        import tensorflow as tf
        tf.keras.backend.clear_session()
        utils.set_seed(C.SEEDS[0])
        hp = mod.search_space(trial)
        hp.update(_common_space(trial))
        total = 0.0
        for tasks in task_groups(mod, single_task):
            model = build(mod, hp, shape, ds["n_servers"], tasks)
            best, _ = fit(model, ds, tasks, C.BO_EPOCHS, 3, trial if len(tasks) == 3 else None)
            total += best
        return total

    return bo.optimise(tag, objective, out_dir / "bo", n_trials=n_trials, max_new=max_new)


def _common_space(trial) -> Dict:
    return {"lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4),
            "head_units": trial.suggest_categorical("head_units", [32, 64, 128]),
            "w_server": trial.suggest_float("w_server", 0.1, 1.0),
            "w_rtt": trial.suggest_float("w_rtt", 0.1, 1.0)}


def train_and_evaluate(model_name: str, ds, out_dir: Path, seed: int, single_task: bool = False,
                       export_onnx: bool = True) -> Dict:
    import tensorflow as tf
    mod = importlib.import_module(f"mtl.{model_name}")
    tag = model_name + ("_st" if single_task else "")
    hp = bo.load_best(tag, out_dir / "bo")
    run_dir = out_dir / tag / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    utils.set_seed(seed)
    tf.keras.backend.clear_session()
    shape = ds["train"]["X"].shape[1:]

    preds, n_params, train_s, latency = {}, 0, 0.0, {}
    for tasks in task_groups(mod, single_task):
        model = build(mod, hp, shape, ds["n_servers"], tasks)
        _, secs = fit(model, ds, tasks, C.MAX_EPOCHS, C.EARLY_STOP_PATIENCE,
                      log_path=run_dir / f"curve_{'_'.join(tasks)}.csv", seed=seed)
        train_s += secs
        n_params += model.count_params()
        preds.update(_as_dict(model, utils.predict_np(model, ds["test"]["X"])))
        lat = utils.inference_latency_ms(model, ds["test"]["X"][0])
        latency = {k: latency.get(k, 0.0) + v for k, v in lat.items()}   # summed over separate models
        utils.save_model(model, run_dir / f"model_{'_'.join(tasks)}.keras")
        if export_onnx:
            utils.export_onnx(model, shape, run_dir / f"model_{'_'.join(tasks)}.onnx",
                              opset=getattr(mod, "ONNX_OPSET", 13))

    test, sc = ds["test"], ds["scaler"]
    li, ri = C.NUMERIC_FEATURES.index("LengthLog"), C.NUMERIC_FEATURES.index("ARTT")
    to_mbps = lambda v: np.expm1(sc.inverse_col(v, li)) * 8 / 1e6
    to_ms = lambda v: sc.inverse_col(v, ri)
    svcs = np.array(C.SERVICES)[test["svc"]]
    true_mbps, true_ms = test["len_bytes"] * 8 / 1e6, test["rtt_ms"]
    result = {"model": tag, "seed": seed, "params": int(n_params), "train_seconds": train_s,
              "latency": latency, "hyperparameters": hp,
              "persistence": {"server_acc": float((test["persist_server"] == test["y_server"]).mean()),
                              "demand_mbps": metrics.regression(true_mbps, to_mbps(test["persist_len"])),
                              "rtt_ms": metrics.regression(true_ms, to_ms(test["persist_rtt"]))}}
    if "server" in preds:
        result["server"] = metrics.classification(test["y_server"], preds["server"])
    if "len" in preds:
        result["demand_mbps"] = metrics.regression(true_mbps, to_mbps(preds["len"].ravel()))
    if "rtt" in preds:
        result["rtt_ms"] = metrics.regression(true_ms, to_ms(preds["rtt"].ravel()))
    if "len" in preds and "rtt" in preds:
        # offline orchestration quality of the deployed slice rule applied to this model
        result["decision"] = decision_eval.evaluate(to_mbps(preds["len"].ravel()), true_mbps,
                                                    to_ms(preds["rtt"].ravel()), true_ms, svcs)
        result["decision_persistence"] = decision_eval.evaluate(
            to_mbps(test["persist_len"]), true_mbps, to_ms(test["persist_rtt"]), true_ms, svcs)
    utils.save_json(result, run_dir / "results.json")
    return result
