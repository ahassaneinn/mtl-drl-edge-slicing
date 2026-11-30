"""Pure JDDQN: service-specific joint server x slice DDQN with the non-oracle state
(no forecaster). Ablation counterpart of MTL-JDDQN and CR-BDDQN."""
from __future__ import annotations

import argparse
from pathlib import Path

import config as C
from drl.common import BaseAgent, build_state, serve, slices_for
from drl.ddqn import JointDDQN
import drl.common as dc


class PureJDDQN(BaseAgent):
    name = "pure_jddqn"
    learns = True
    extra_global = 0
    extra_cand = 0

    def __init__(self, out_dir, seed):
        super().__init__(out_dir, seed)
        dim = dc.GLOBAL_DIM + self.extra_global + C.MAX_CANDIDATES * (dc.CAND_DIM + self.extra_cand)
        self.nets = {f: JointDDQN(dim, len(slices_for(f)), seed + i) for i, f in enumerate(("video", "gaming"))}

    def features(self, msg):
        return None, None                      # hook for MTL-JDDQN

    def decide(self, msg):
        fam = C.family(msg["service"])
        g, cnd = self.features(msg)
        state, n = build_state(msg, self.stats, g, cnd)
        net = self.nets[fam]
        a = net.act(state, n, self.training)
        cand, sl = divmod(a, net.n_slices)
        return int(msg["candidates"][cand]["server_id"]), slices_for(fam)[sl], state, a, n

    def store(self, p, done):
        self.nets[p.fam].replay.add(p.state, p.action, p.outcome["_reward"], p.next_state, float(done), p.next_n)

    def learn(self, steps):
        out = {}
        for fam, net in self.nets.items():
            for k, v in net.learn(steps or 4000).items():
                out[f"learn_{fam}_{k}"] = v
                self.ep_log[f"learn_{fam}_{k}"] = v
        return out

    def save(self):
        for fam, net in self.nets.items():
            net.save(self.out_dir / f"{fam}_online.keras")


def main(cls=PureJDDQN):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=C.SEEDS[0])
    ap.add_argument("--out", type=Path, default=C.OUTPUT_DIR / "drl")
    ap.add_argument("--port", type=int, default=C.AGENT_PORTS[cls.name])
    a = ap.parse_args()
    serve(cls(a.out, a.seed), a.port)


if __name__ == "__main__":
    main()
