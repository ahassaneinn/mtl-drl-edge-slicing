"""Conformal calibration of quantile forecasts (pure numpy; no TensorFlow needed).

* SplitConformalUpper: one-sided split conformal on the validation set, per
  service family. Turns a predicted upper quantile into a bound with a
  finite-sample coverage guarantee  P(y <= bound) >= 1 - alpha.
* AdaptiveConformal : online adaptive conformal inference (Gibbs & Candes, 2021)
  used by the DRL agents to keep coverage on the live simulation, where the
  input distribution differs from training.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np


class SplitConformalUpper:
    def __init__(self, alpha_by_group: Dict[str, float]):
        self.alpha = dict(alpha_by_group)
        self.offset: Dict[str, float] = {}

    def fit(self, y: np.ndarray, q_upper: np.ndarray, groups: np.ndarray) -> "SplitConformalUpper":
        for g, a in self.alpha.items():
            m = groups == g
            if m.sum() == 0:
                self.offset[g] = 0.0
                continue
            scores = np.sort(y[m] - q_upper[m])            # positive = under-covered
            n = len(scores)
            k = int(np.ceil((n + 1) * (1 - a))) - 1
            self.offset[g] = float(scores[min(max(k, 0), n - 1)])
        return self

    def upper(self, q_upper: np.ndarray, groups: np.ndarray) -> np.ndarray:
        off = np.array([self.offset.get(g, 0.0) for g in groups])
        return q_upper + off

    def coverage(self, y, q_upper, groups) -> Dict[str, float]:
        b = self.upper(q_upper, groups)
        return {g: float((y[groups == g] <= b[groups == g]).mean()) for g in self.alpha
                if (groups == g).any()}

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"alpha": self.alpha, "offset": self.offset}, indent=1))

    @classmethod
    def load(cls, path: Path) -> "SplitConformalUpper":
        d = json.loads(Path(path).read_text())
        obj = cls(d["alpha"])
        obj.offset = {k: float(v) for k, v in d["offset"].items()}
        return obj


class AdaptiveConformal:
    """alpha_t+1 = alpha_t + gamma * (alpha_target - err_t); bound uses quantile 1-alpha_t
    of a sliding window of recent scores."""

    def __init__(self, alpha: float, gamma: float = 0.005, window: int = 2000, init_offset: float = 0.0):
        self.target = alpha
        self.alpha_t = alpha
        self.gamma = gamma
        self.window = window
        self.scores = []
        self.init_offset = init_offset

    def offset(self) -> float:
        if len(self.scores) < 50:
            return self.init_offset
        a = float(np.clip(self.alpha_t, 1e-3, 0.999))
        return float(np.quantile(self.scores, 1 - a))

    def update(self, y: float, q_upper: float) -> None:
        bound = q_upper + self.offset()
        err = 1.0 if y > bound else 0.0
        self.alpha_t += self.gamma * (self.target - err)
        self.scores.append(y - q_upper)
        if len(self.scores) > self.window:
            self.scores.pop(0)
