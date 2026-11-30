"""Stage 1: prediction-driven orchestration with the offline-trained forecasters.

One agent class for every Stage 1 method, all on the same protocol as the DRL agents:
  * MT-EUA (ours, 7 backbones)      mt_dnn, mt_lstm, mt_gru, mt_transformer, mt_autoformer,
                                    mt_fedformer, mt_tft
  * single-task ablation            mt_<backbone>_st  (three separate models)
  * literature SOTA forecasters      st_lsttn, st_stft, st_tft
Decision = the forecaster's next-server prediction (restricted to trained servers that host the
user's service) and the deployed slice rule applied to the predicted demand / RTT. The model
input is the user's causal history (completed outcomes + past trace rows), never the current
flow. Before 60 observations exist the agent falls back to "nearest candidate + rule on the
last observation" (counted in the episode log as fallback_*).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from drl.common import BaseAgent, build_state, rule_slice, serve, slices_for
from drl.forecast_client import FeatureBuilder, OnnxModels, onnx_paths

SPLIT_DIR = C.ARTIFACTS_DIR / "split"


class Stage1(BaseAgent):
    learns = False

    def __init__(self, out_dir, seed, model: str):
        self.name = model
        super().__init__(out_dir, seed)
        d = C.ARTIFACTS_DIR / "mtl" / model / f"seed{seed}"
        paths = onnx_paths(d)
        if not paths:
            raise SystemExit(f"no ONNX model in {d}")
        self.net = OnnxModels(paths)
        self.fb = FeatureBuilder(SPLIT_DIR)
        idx = json.loads((SPLIT_DIR / "server_index.json").read_text())        # ip -> class
        servers = pd.read_csv(C.REPLAY_DIR / "servers.csv")
        ip_to_sid = dict(zip(servers["ip"], servers["server_id"]))
        n_cls = len(idx) + 1                                                     # + 'unknown'
        self.cls_to_sid = np.full(n_cls, -1, np.int64)
        for ip, c in idx.items():
            self.cls_to_sid[c] = ip_to_sid.get(ip, -1)
        self.allowed = {}
        for svc in C.SERVICES:
            m = np.zeros(n_cls, bool)
            for ip, svcs in zip(servers["ip"], servers["services"].fillna("")):
                if svc in svcs.split(";") and ip in idx:
                    m[idx[ip]] = True
            self.allowed[svc] = m
        print(f"[{model}] {len(paths)} ONNX file(s): {', '.join(p.name for p in paths)}", flush=True)

    def decide(self, msg):
        fam, svc = C.family(msg["service"]), msg["service"]
        cands = msg["candidates"][: C.MAX_CANDIDATES]
        state, n = build_state(msg, self.stats)
        key = (str(msg["user"]), svc)
        x = self.fb.window(self.history.rows.get(key, []), svc)
        if x is None:
            self.ep_log[f"fallback_{fam}"] += 1
            obs = msg.get("observed") or {}
            last = max(obs.get("last_len_bytes", 0), 0) * 8 / 1e6
            ci = int(np.argmin([float(c.get("geo_rtt_ms", 0)) for c in cands])) if cands else 0
            sid = int(cands[ci]["server_id"]) if cands else int(msg.get("prev_server_id", -1))
            sl = rule_slice(fam, svc, last if last > 0 else 5.0, obs.get("last_rtt_ms", -1))
        else:
            out = self.net(x)
            proba = np.asarray(out["server"])[0]
            proba = np.where(self.allowed[svc][: len(proba)], proba, -1.0)
            sid = int(self.cls_to_sid[int(proba.argmax())])
            if sid < 0 and cands:
                sid = int(cands[0]["server_id"])
            demand = float(self.fb.demand_mbps(np.ravel(out["len"])[0]))
            rtt = float(self.fb.rtt_ms(np.ravel(out["rtt"])[0]))
            sl = rule_slice(fam, svc, demand, rtt)
            self.ep_log[f"assisted_{fam}"] += 1
        ids = [int(c["server_id"]) for c in cands]
        ci = ids.index(sid) if sid in ids else 0
        if sid not in ids:
            self.ep_log[f"outside_candidates_{fam}"] += 1
        return sid, sl, state, ci * len(slices_for(fam)) + slices_for(fam).index(sl), n

    def _write_episode_log(self) -> None:
        extra = {k: v for k, v in self.ep_log.items() if k.startswith(("fallback_", "outside_"))}
        for k, v in extra.items():
            self.ep_log["assisted_" + k] = v           # BaseAgent logs keys starting with assisted_
        super()._write_episode_log()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="e.g. mt_gru, mt_gru_st, st_lsttn")
    ap.add_argument("--seed", type=int, default=C.SEEDS[0])
    ap.add_argument("--out", type=Path, default=C.OUTPUT_DIR / "drl")
    ap.add_argument("--port", type=int, required=True)
    a = ap.parse_args()
    serve(Stage1(a.out, a.seed, a.model), a.port)


if __name__ == "__main__":
    main()
