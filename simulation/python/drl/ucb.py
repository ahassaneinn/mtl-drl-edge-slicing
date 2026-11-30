"""SOTA baseline: UCB multi-armed bandit server selection (bandit-based RL
allocation, Wang et al. 2022). Arms = candidate servers per service; reward =
the shared reward; slice = deployed rule on the user's last observed demand.
No warm start from historical labels (same information as every other agent)."""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import config as C
from drl.common import BaseAgent, build_state, rule_slice, serve, slices_for

UCB_C = 0.15


class UCB(BaseAgent):
    name = "ucb"
    learns = True

    def __init__(self, out_dir, seed):
        super().__init__(out_dir, seed)
        self.n = defaultdict(float)
        self.mean = defaultdict(float)
        self.t = defaultdict(float)

    def decide(self, msg):
        fam, svc = C.family(msg["service"]), msg["service"]
        cands = msg["candidates"][: C.MAX_CANDIDATES]
        state, n = build_state(msg, self.stats)
        self.t[svc] += 1
        scores = []
        for c in cands:
            k = (svc, int(c["server_id"]))
            if self.n[k] == 0:
                scores.append(np.inf if self.training else -np.inf)
            else:
                bonus = UCB_C * math.sqrt(2 * math.log(self.t[svc]) / self.n[k]) if self.training else 0
                scores.append(self.mean[k] + bonus)
        scores = np.array(scores)
        if np.all(np.isneginf(scores)):
            scores = -np.array([float(c.get("geo_rtt_ms", 0)) for c in cands])
        ci = int(scores.argmax())
        obs = msg.get("observed") or {}
        last = max(obs.get("last_len_bytes", 0), 0) * 8 / 1e6
        sl = rule_slice(fam, svc, last if last > 0 else 5.0, obs.get("last_rtt_ms", -1))
        return int(cands[ci]["server_id"]), sl, state, ci * len(slices_for(fam)) + slices_for(fam).index(sl), n

    def store(self, p, done):
        k = (p.service, p.server_id)
        self.n[k] += 1
        self.mean[k] += (p.outcome["_reward"] - self.mean[k]) / self.n[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=C.SEEDS[0])
    ap.add_argument("--out", type=Path, default=C.OUTPUT_DIR / "drl")
    ap.add_argument("--port", type=int, default=C.AGENT_PORTS["ucb"])
    a = ap.parse_args()
    serve(UCB(a.out, a.seed), a.port)


if __name__ == "__main__":
    main()
