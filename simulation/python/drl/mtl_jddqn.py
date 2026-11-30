"""MTL-JDDQN: Pure JDDQN + the Stage 2 two-task forecaster.

Design notes:
  * Forecasts are APPENDED to the non-oracle state (which never contains the true
    current demand/RTT).
  * The forecaster is fed the user's causal history of completed outcomes in its
    training feature order, for BOTH video and gaming.
  * A validity flag and a per-candidate "history server" flag let the agent learn
    when a forecast made on one server applies to another candidate.
"""
from __future__ import annotations

import numpy as np

import config as C
from drl.forecast_client import ForecastClient
from drl.pure_jddqn import PureJDDQN, main

SPLIT_DIR = C.ARTIFACTS_DIR / "split"


def forecaster_path(seed: int):
    """Forecaster trained on Windows with the same seed as this agent run."""
    return C.ARTIFACTS_DIR / "mtl" / "forecaster_gru2" / f"seed{seed}" / "model_len_rtt.keras"


class MTLJDDQN(PureJDDQN):
    name = "mtl_jddqn"
    extra_global = 3       # forecast demand, forecast RTT, validity
    extra_cand = 1         # candidate == server of the history window

    def __init__(self, out_dir, seed):
        super().__init__(out_dir, seed)
        self.fc = ForecastClient(forecaster_path(seed), SPLIT_DIR, quantile=False)
        self.assisted = 0

    def features(self, msg):
        key = (str(msg["user"]), msg["service"])
        pred = self.fc.predict(self.history.rows.get(key, []), msg["service"])
        hist_server = self.history.servers.get(key, -1)
        cand = np.zeros((C.MAX_CANDIDATES, 1), np.float32)
        for i, c in enumerate(msg["candidates"][: C.MAX_CANDIDATES]):
            cand[i, 0] = 1.0 if int(c["server_id"]) == hist_server else 0.0
        if pred is None:
            return [0.0, 0.0, 0.0], cand
        self.assisted += 1
        self.ep_log["assisted_" + C.family(msg["service"])] += 1
        return [min(pred["demand_mbps"][0] / 40, 2), min(pred["rtt_ms"][0] / 150, 2), 1.0], cand


if __name__ == "__main__":
    main(MTLJDDQN)
