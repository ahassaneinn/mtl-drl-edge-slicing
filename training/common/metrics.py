"""Offline metrics (pure numpy). Values are reported in original units."""
from __future__ import annotations

from typing import Dict

import numpy as np


def regression(y_true: np.ndarray, y_pred: np.ndarray, tau: float = 0.10) -> Dict[str, float]:
    y_true = np.asarray(y_true, float).ravel()
    y_pred = np.asarray(y_pred, float).ravel()
    e = y_pred - y_true
    return {
        "MAE": float(np.abs(e).mean()),
        "RMSE": float(np.sqrt((e ** 2).mean())),
        "MSE": float((e ** 2).mean()),
        "UnderRate": float((e < 0).mean()),
        "SevereUnderRate": float((y_pred < (1 - tau) * y_true).mean()),
        "SevereOverRate": float((y_pred > (1 + tau) * y_true).mean()),
    }


def classification(y_true: np.ndarray, proba: np.ndarray) -> Dict[str, float]:
    pred = proba.argmax(axis=1)
    top3 = np.argsort(-proba, axis=1)[:, :3]
    return {"Accuracy": float((pred == y_true).mean()),
            "Top3": float((top3 == y_true[:, None]).any(axis=1).mean())}


def mean_ci(values, conf: float = 0.95) -> Dict[str, float]:
    """Mean and t-based confidence half-width across seeds."""
    from scipy import stats
    v = np.asarray(values, float)
    if len(v) < 2:
        return {"mean": float(v.mean()), "ci": 0.0, "n": len(v)}
    h = stats.t.ppf((1 + conf) / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return {"mean": float(v.mean()), "ci": float(h), "n": int(len(v))}
