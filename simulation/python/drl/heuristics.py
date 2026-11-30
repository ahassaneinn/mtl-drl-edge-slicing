"""Conventional heuristic baselines.

* heur_nearest      : lowest-RTT candidate (measured EWMA if seen, else geographic),
                      slice by the deployed rule from the user's LAST observed demand.
* heur_least_loaded : among candidates within 1.5x the best RTT estimate, the one with
                      the fewest active flows; same slice rule.
* heur_random       : uniformly random candidate and slice (lower bound).
All use the same non-oracle information as the learning agents.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import config as C
from drl.common import BaseAgent, build_state, rule_slice, serve, slices_for


class Heuristic(BaseAgent):
    learns = False

    def __init__(self, out_dir, seed, kind):
        self.name = f"heur_{kind}"
        self.kind = kind
        super().__init__(out_dir, seed)

    def _rtt_est(self, fam, c):
        thr, rtt, _, seen = self.stats.features(fam, int(c["server_id"]))
        return rtt * 150 if seen else float(c.get("geo_rtt_ms", 0))

    def decide(self, msg):
        fam, svc = C.family(msg["service"]), msg["service"]
        cands = msg["candidates"][: C.MAX_CANDIDATES]
        state, n = build_state(msg, self.stats)
        obs = msg.get("observed") or {}
        last_mbps = max(obs.get("last_len_bytes", 0), 0) * 8 / 1e6
        last_rtt = obs.get("last_rtt_ms", -1)
        if self.kind == "random":
            ci = int(self.rng.integers(n))
            sl = slices_for(fam)[int(self.rng.integers(len(slices_for(fam))))]
        else:
            est = np.array([self._rtt_est(fam, c) for c in cands])
            if self.kind == "nearest":
                ci = int(est.argmin())
            else:
                near = np.flatnonzero(est <= 1.5 * est.min() + 1e-9)
                loads = np.array([self.stats.active[int(cands[i]["server_id"])] for i in near])
                ci = int(near[loads.argmin()])
            sl = rule_slice(fam, svc, last_mbps if last_mbps > 0 else 5.0, last_rtt)
        action = ci * len(slices_for(fam)) + slices_for(fam).index(sl)
        return int(cands[ci]["server_id"]), sl, state, action, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["nearest", "least_loaded", "random"], required=True)
    ap.add_argument("--seed", type=int, default=C.SEEDS[0])
    ap.add_argument("--out", type=Path, default=C.OUTPUT_DIR / "drl")
    ap.add_argument("--port", type=int, default=None)
    a = ap.parse_args()
    serve(Heuristic(a.out, a.seed, a.kind), a.port or C.AGENT_PORTS[f"heur_{a.kind}"])


if __name__ == "__main__":
    main()
