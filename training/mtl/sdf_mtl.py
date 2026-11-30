"""NOVEL: SDF-MTL -- Slice-aware, Decision-Focused, conformally calibrated
Multitask forecaster.

What is new compared with MT-EUA and with cost-aware forecasters such as DeepCog:
  1. Quantile heads (monotone by construction) for next-step demand and RTT,
     alongside next-server classification, from one shared encoder.
  2. A decision-focused term (common.losses.slice_decision_loss) that relaxes the
     real slice catalogue with a softmax and charges the price and SLA shortfall
     of the slice the predicted quantile would select, evaluated with the true
     next-step demand. The model is trained on the orchestration cost it causes.
  3. Per-family split-conformal calibration on the validation split, giving an
     upper bound with a finite-sample coverage guarantee; the bound is what the
     CR-BDDQN agent's safety shield and state use online (with adaptive
     conformal updates).

Run through run_all.py (stages: bo / train).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import tensorflow as tf

import config as C
from common import bo, data, decision_eval, metrics, utils
from common.conformal import SplitConformalUpper
from common.custom_layers import Monotone

NAME = "sdf_mtl"
FLAT_INPUT = False
NQ = len(C.QUANTILES)


def search_space(trial) -> Dict:
    return {"units": trial.suggest_categorical("units", [64, 128, 192]),
            "att_heads": trial.suggest_categorical("att_heads", [0, 2, 4]),
            "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4),
            "w_server": trial.suggest_float("w_server", 0.1, 1.0),
            "w_dec": trial.suggest_float("w_dec", 0.05, 2.0, log=True),
            "temperature": trial.suggest_float("temperature", 0.01, 0.2, log=True)}


def _monotone_quantiles(h, name):
    return Monotone(name=name)(tf.keras.layers.Dense(NQ, name=f"{name}_raw")(h))


def build(hp: Dict, input_shape, n_servers: int, scaler):
    import tensorflow as tf
    from common.losses import pinball_loss, slice_decision_loss
    li, ri = C.NUMERIC_FEATURES.index("LengthLog"), C.NUMERIC_FEATURES.index("ARTT")
    inp = tf.keras.Input(shape=input_shape, name="input")
    h = tf.keras.layers.GRU(hp.get("units", 128), return_sequences=True)(inp)
    h = tf.keras.layers.LayerNormalization()(h)
    if hp.get("att_heads", 0):
        a = tf.keras.layers.MultiHeadAttention(hp["att_heads"], hp.get("units", 128) // hp["att_heads"])(h, h)
        h = tf.keras.layers.LayerNormalization()(h + a)
    h = tf.keras.layers.GRU(hp.get("units", 128) // 2)(h)
    h = tf.keras.layers.Dropout(hp.get("dropout", 0.2))(h)
    server = tf.keras.layers.Dense(n_servers, activation="softmax", name="server")(
        tf.keras.layers.Dense(64, activation="gelu")(h))
    qh = tf.keras.layers.Dense(64, activation="gelu")(h)
    q = tf.keras.layers.Concatenate(name="q")([_monotone_quantiles(qh, "len_q"), _monotone_quantiles(qh, "rtt_q")])
    model = tf.keras.Model(inp, {"server": server, "q": q}, name=NAME)

    pin = pinball_loss()
    dec = slice_decision_loss(scaler.mean_[li], scaler.std_[li], scaler.mean_[ri], scaler.std_[ri],
                              temperature=hp.get("temperature", 0.05))
    w_dec = hp.get("w_dec", 0.5)

    def q_loss(y_true, y_pred):            # y_true = [len, rtt, service]
        return (pin(y_true[:, 0], y_pred[:, :NQ]) + pin(y_true[:, 1], y_pred[:, NQ:])
                + w_dec * dec(y_true, y_pred))
    model.compile(optimizer=tf.keras.optimizers.Adam(hp.get("lr", 1e-3), clipnorm=1.0),
                  loss={"server": "sparse_categorical_crossentropy", "q": q_loss},
                  loss_weights={"server": hp.get("w_server", 0.3), "q": 1.0})
    return model


def _predict(model, X):
    out = utils.predict_np(model, X)
    return out if isinstance(out, dict) else dict(zip(model.output_names, out))


def _y(split):
    return {"server": split["y_server"],
            "q": np.stack([split["y_len"], split["y_rtt"], split["svc"].astype(np.float32)], axis=1)}


def _decision_objective(model, split, scaler) -> float:
    """Validation objective for BO and early stopping: offline decision cost
    (price + 4 x violation rate) using the 0.95 quantile, plus server error."""
    out = _predict(model, split["X"])
    li, ri = C.NUMERIC_FEATURES.index("LengthLog"), C.NUMERIC_FEATURES.index("ARTT")
    d = np.expm1(scaler.inverse_col(out["q"][:, NQ - 1], li)) * 8 / 1e6
    r = scaler.inverse_col(out["q"][:, 2 * NQ - 1], ri)
    svcs = np.array(C.SERVICES)[split["svc"]]
    ev = decision_eval.evaluate(d, split["len_bytes"] * 8 / 1e6, r, split["rtt_ms"], svcs)
    cost = (ev.get("video_price", 0) + 4 * ev.get("video_underprovision_rate", 0)
            + ev.get("gaming_price", 0) + 4 * ev.get("gaming_unprotected_rate", 0)
            + ev.get("gaming_wasted_rate", 0))
    return cost + (1 - float((out["server"].argmax(1) == split["y_server"]).mean()))


def _fit(model, ds, epochs, patience, trial=None, log_path=None):
    """One model.fit() call (one input pipeline per model); the decision objective is
    evaluated on the validation split after every epoch for pruning and early stopping."""
    import tensorflow as tf
    val, scaler = ds["val"], ds["scaler"]
    state = {"best": np.inf, "best_w": None, "wait": 0}

    class EpochObjective(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            obj = _decision_objective(self.model, val, scaler)
            if log_path:
                utils.append_csv_row(log_path, {"epoch": epoch, "train_loss": (logs or {}).get("loss"),
                                                "val_objective": obj})
            if obj < state["best"] - 1e-4:
                state.update(best=obj, best_w=self.model.get_weights(), wait=0)
            else:
                state["wait"] += 1
                if state["wait"] >= patience:
                    self.model.stop_training = True
            if trial is not None:
                import optuna
                trial.report(obj, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

    model.fit(ds["train"]["X"], _y(ds["train"]), epochs=epochs, batch_size=C.BATCH_SIZE,
              shuffle=True, verbose=2, callbacks=[EpochObjective()])
    if state["best_w"] is not None:
        model.set_weights(state["best_w"])
    return state["best"]


def run_bo(ds, out_dir: Path, n_trials=C.BO_TRIALS, max_new=None):
    from mtl.trainer import bo_view
    ds = bo_view(ds)

    def objective(trial):
        import tensorflow as tf
        tf.keras.backend.clear_session()
        utils.set_seed(C.SEEDS[0])
        model = build(search_space(trial), ds["train"]["X"].shape[1:], ds["n_servers"], ds["scaler"])
        return _fit(model, ds, C.BO_EPOCHS, 3, trial)
    return bo.optimise(NAME, objective, out_dir / "bo", n_trials=n_trials, max_new=max_new)


def train_and_evaluate(ds, out_dir: Path, seed: int) -> Dict:
    import tensorflow as tf
    hp = bo.load_best(NAME, out_dir / "bo")
    run_dir = out_dir / NAME / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    utils.set_seed(seed)
    tf.keras.backend.clear_session()
    model = build(hp, ds["train"]["X"].shape[1:], ds["n_servers"], ds["scaler"])
    _fit(model, ds, C.MAX_EPOCHS, C.EARLY_STOP_PATIENCE, log_path=run_dir / "curve.csv")

    sc = ds["scaler"]
    li, ri = C.NUMERIC_FEATURES.index("LengthLog"), C.NUMERIC_FEATURES.index("ARTT")

    def decode(split):
        out = _predict(model, split["X"])
        q = out["q"]
        return (out["server"], np.expm1(sc.inverse_col(q[:, :NQ], li)) * 8 / 1e6,
                sc.inverse_col(q[:, NQ:], ri))

    # conformal calibration on validation (video: demand bound, gaming: RTT bound)
    _, d_val, r_val = decode(ds["val"])
    fam_val = np.array([C.family(C.SERVICES[i]) for i in ds["val"]["svc"]])
    cal_d = SplitConformalUpper({"video": C.CONFORMAL_ALPHA["video"]}).fit(
        ds["val"]["len_bytes"] * 8 / 1e6, d_val[:, -1], fam_val)
    cal_r = SplitConformalUpper({"gaming": C.CONFORMAL_ALPHA["gaming"]}).fit(
        ds["val"]["rtt_ms"], r_val[:, -1], fam_val)
    cal_d.save(run_dir / "conformal_demand.json")
    cal_r.save(run_dir / "conformal_rtt.json")

    proba, d_te, r_te = decode(ds["test"])
    fam = np.array([C.family(C.SERVICES[i]) for i in ds["test"]["svc"]])
    svcs = np.array(C.SERVICES)[ds["test"]["svc"]]
    true_d, true_r = ds["test"]["len_bytes"] * 8 / 1e6, ds["test"]["rtt_ms"]
    d_bound, r_bound = cal_d.upper(d_te[:, -1], fam), cal_r.upper(r_te[:, -1], fam)
    result = {
        "model": NAME, "seed": seed, "params": int(model.count_params()), "hyperparameters": hp,
        "latency": utils.inference_latency_ms(model, ds["test"]["X"][0]),
        "server": metrics.classification(ds["test"]["y_server"], proba),
        "demand_mbps_median": metrics.regression(true_d, d_te[:, 0]),
        "rtt_ms_median": metrics.regression(true_r, r_te[:, 0]),
        "coverage_demand": cal_d.coverage(true_d, d_te[:, -1], fam),
        "coverage_rtt": cal_r.coverage(true_r, r_te[:, -1], fam),
        "decision_median": decision_eval.evaluate(d_te[:, 0], true_d, r_te[:, 0], true_r, svcs),
        "decision_conformal": decision_eval.evaluate(d_bound, true_d, r_bound, true_r, svcs),
    }
    utils.save_json(result, run_dir / "results.json")
    utils.save_model(model, run_dir / "model.keras")
    utils.export_onnx(model, ds["train"]["X"].shape[1:], run_dir / "model.onnx")
    return result
