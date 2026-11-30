"""Online wrappers around the trained forecasters (Stage 1 MT-EUA / SOTA, Stage 2 GRU, SDF-MTL).

Builds the model input from the user's causal history of COMPLETED outcomes (as reported by
ns-3, or past trace rows sent in a `history` message), scaled with the train-only scaler
exported by common/data.py, in exactly the training feature order. Returns predictions in
original units.

Backends: ONNX Runtime is used whenever the .onnx export exists next to the .keras file (it
does for every model trained on Windows, including mt_tft whose .keras save failed); Keras
is the fallback. ONNX avoids Keras version mismatches between the Windows and Linux machines.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

import config as C


class FeatureBuilder:
    def __init__(self, split_dir: Path):
        sc = json.loads((Path(split_dir) / "scaler.json").read_text())
        self.mean, self.std = np.array(sc["mean"]), np.array(sc["std"])
        self.li, self.ri = C.NUMERIC_FEATURES.index("LengthLog"), C.NUMERIC_FEATURES.index("ARTT")

    def row(self, r: Dict, service: str) -> np.ndarray:
        tod = 2 * math.pi * (float(r.get("time_s", 0)) % 86400) / 86400
        raw = {"LengthLog": math.log1p(max(r["len_bytes"], 0)), "ARTT": r["rtt_ms"],
               "ServerLon": r.get("server_lon", 0), "ServerLat": r.get("server_lat", 0),
               "UserLon": r.get("user_lon", 0), "UserLat": r.get("user_lat", 0),
               "SrcConnectedPeers": r.get("peers", 0),
               "SrcTotalBytesLog": math.log1p(max(r.get("src_total_bytes", 0), 0)),
               "tod_sin": math.sin(tod), "tod_cos": math.cos(tod)}
        num = (np.array([raw[k] for k in C.NUMERIC_FEATURES]) - self.mean) / self.std
        onehot = np.array([1.0 if service == s else 0.0 for s in C.SERVICES])
        return np.concatenate([num, onehot]).astype(np.float32)

    def window(self, rows, service: str) -> Optional[np.ndarray]:
        rows = list(rows)
        if len(rows) < C.SEQ_LEN:
            return None
        return np.stack([self.row(r, service) for r in rows[-C.SEQ_LEN:]])[None]

    def demand_mbps(self, scaled):
        return np.expm1(np.asarray(scaled) * self.std[self.li] + self.mean[self.li]) * 8 / 1e6

    def rtt_ms(self, scaled):
        return np.asarray(scaled) * self.std[self.ri] + self.mean[self.ri]


class OnnxModels:
    """One or more ONNX sessions (single-task ablations are three files); outputs are merged
    by name. A rank-2 input (the flat DNN) receives only the last row of the window."""

    def __init__(self, paths: List[Path]):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sessions = [ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
                         for p in paths]

    def __call__(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        out = {}
        for s in self.sessions:
            inp = s.get_inputs()[0]
            xi = x[:, -1, :] if len(inp.shape) == 2 else x
            for o, v in zip(s.get_outputs(), s.run(None, {inp.name: xi.astype(np.float32)})):
                out[o.name] = v
        return out


def onnx_paths(model_dir: Path) -> List[Path]:
    """Multi-task export if present, otherwise the single-task files."""
    multi = sorted(Path(model_dir).glob("model_server_len_rtt.onnx")) or sorted(Path(model_dir).glob("model_len_rtt.onnx"))
    if multi:
        return multi
    single = [Path(model_dir) / f"model_{t}.onnx" for t in ("server", "len", "rtt")]
    single = [p for p in single if p.exists()]
    if single:
        return single
    return sorted(Path(model_dir).glob("model.onnx"))


class ForecastClient:
    """Stage 2 forecasters used inside the DRL agents (forecaster_gru2, SDF-MTL)."""

    def __init__(self, model_path: Path, split_dir: Path, quantile: bool):
        self.fb = FeatureBuilder(split_dir)
        self.quantile = quantile
        onnx = Path(model_path).with_suffix(".onnx")
        if onnx.exists():
            self.onnx, self.model = OnnxModels([onnx]), None
        else:
            import tensorflow as tf
            import common.custom_layers  # noqa: F401  (registers the SDF-MTL quantile layer)
            self.onnx = None
            self.model = tf.keras.models.load_model(model_path, compile=False, safe_mode=False)

    def _run(self, x):
        if self.onnx is not None:
            return self.onnx(x)
        out = self.model(x, training=False)
        out = out if isinstance(out, dict) else dict(zip(self.model.output_names, out))
        return {k: np.asarray(v) for k, v in out.items()}

    def predict(self, rows, service: str) -> Optional[Dict[str, np.ndarray]]:
        x = self.fb.window(rows, service)
        if x is None:
            return None
        out = self._run(x)
        if self.quantile:                                      # SDF-MTL
            q = np.asarray(out["q"])[0]
            nq = len(C.QUANTILES)
            return {"demand_mbps": self.fb.demand_mbps(q[:nq]), "rtt_ms": self.fb.rtt_ms(q[nq:]),
                    "server_proba": np.asarray(out["server"])[0]}
        d = float(self.fb.demand_mbps(np.ravel(out["len"])[0]))
        r = float(self.fb.rtt_ms(np.ravel(out["rtt"])[0]))
        return {"demand_mbps": np.array([d]), "rtt_ms": np.array([r])}
