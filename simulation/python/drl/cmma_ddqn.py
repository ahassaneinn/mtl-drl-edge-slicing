"""SOTA baseline: CMMA-DDQN -- Cooperative Multi-agent DDQN (Seid et al., 2023),
re-implemented on the shared protocol. Each service family has a client DDQN that
proposes its top-K joint (server, slice) actions; a master DDQN chooses among the
proposals using load and price features. Client reward = 0.75 individual + 0.25
team; master reward = 0.5 individual + 0.5 team, where the team term penalises
overload of the chosen server. Clients are trained from scratch (no warm start
from another agent's weights)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import config as C
import drl.common as dc
from drl.common import BaseAgent, Replay, build_state, epsilon, serve, slice_price, slices_for
from drl.ddqn import JointDDQN, q_network

TOP_K = 5
P_FEATS = 5
CAPACITY_FLOWS = 50.0


class CMMADDQN(BaseAgent):
    name = "cmma_ddqn"
    learns = True

    def __init__(self, out_dir, seed):
        import tensorflow as tf
        super().__init__(out_dir, seed)
        dim = dc.GLOBAL_DIM + C.MAX_CANDIDATES * dc.CAND_DIM
        self.clients = {f: JointDDQN(dim, len(slices_for(f)), seed + i) for i, f in enumerate(("video", "gaming"))}
        self.mdim = dc.GLOBAL_DIM + TOP_K * P_FEATS
        self.master = q_network(self.mdim, TOP_K, (128, 128))
        self.master_t = q_network(self.mdim, TOP_K, (128, 128))
        self.master_t.set_weights(self.master.get_weights())
        self.mopt = tf.keras.optimizers.Adam(1e-4, clipnorm=10.0)
        self.mreplay = Replay(C.REPLAY_CAPACITY, self.mdim, seed + 7)
        self.mdec, self.msteps = 0, 0

    def decide(self, msg):
        fam = C.family(msg["service"])
        st, n = build_state(msg, self.stats)
        cl = self.clients[fam]
        K = cl.n_slices
        q = cl.q(st)[: n * K]
        if self.training:
            cl.decisions += 1
        props = np.argsort(-q)[:TOP_K]
        if self.training and self.rng.random() < epsilon(cl.decisions):
            props[0] = int(self.rng.integers(n * K))
        feats = np.zeros((TOP_K, P_FEATS), np.float32)
        for j, a in enumerate(props):
            ci, si = divmod(int(a), K)
            sid = int(msg["candidates"][ci]["server_id"])
            feats[j] = [j / TOP_K, self.stats.active[sid] / CAPACITY_FLOWS,
                        slice_price(slices_for(fam)[si]) / 0.48,
                        float(msg["candidates"][ci].get("geo_rtt_ms", 0)) / 150, (q[a] - q.max()) / 10]
        mstate = np.concatenate([st[: dc.GLOBAL_DIM], feats.ravel()]).astype(np.float32)
        if self.training:
            self.mdec += 1
        if self.training and self.rng.random() < epsilon(self.mdec):
            k = int(self.rng.integers(len(props)))
        else:
            k = int(self.master(mstate[None], training=False).numpy()[0][: len(props)].argmax())
        a = int(props[k])
        ci, si = divmod(a, K)
        self._m = (mstate, k)
        return int(msg["candidates"][ci]["server_id"]), slices_for(fam)[si], st, a, n

    def handle(self, msg):
        resp = super().handle(msg)
        if msg["type"] == "choose":
            p = self.traj.by_id.get(int(msg["decision_id"]))
            if p is not None:
                p.master = self._m
        return resp

    def store(self, p, done):
        load = self.stats.active[p.server_id] / CAPACITY_FLOWS
        team = -max(load - 1.0, 0.0) - 0.5 * p.outcome["_violation"]
        r = p.outcome["_reward"]
        self.clients[p.fam].replay.add(p.state, p.action, 0.75 * r + 0.25 * team, p.next_state, float(done), p.next_n)
        ms, k = p.master
        self.mreplay.add(ms, k, 0.5 * r + 0.5 * team, ms, 1.0, TOP_K)    # master: one-step decisions

    def learn(self, steps):
        import tensorflow as tf
        out = {}
        for fam, cl in self.clients.items():
            for kk, v in cl.learn(steps or 4000).items():
                out[f"learn_{fam}_{kk}"] = v
        if self.mreplay.size >= 2048:
            hub = tf.keras.losses.Huber()
            for _ in range(steps or 4000):
                s, a, r, *_ = self.mreplay.sample(C.DRL_BATCH)
                with tf.GradientTape() as tape:
                    qa = tf.gather(self.master(s, training=True), a[:, None], batch_dims=1)[:, 0]
                    loss = hub(r, qa)
                g = tape.gradient(loss, self.master.trainable_variables)
                self.mopt.apply_gradients(zip(g, self.master.trainable_variables))
                self.msteps += 1
                if self.msteps % C.TARGET_SYNC == 0:
                    self.master_t.set_weights(self.master.get_weights())
            out["learn_master_loss"] = float(loss)
        self.ep_log.update(out)
        return out

    def save(self):
        for fam, cl in self.clients.items():
            cl.save(self.out_dir / f"{fam}_client.keras")
        self.master.save(self.out_dir / "master.keras")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=C.SEEDS[0])
    ap.add_argument("--out", type=Path, default=C.OUTPUT_DIR / "drl")
    ap.add_argument("--port", type=int, default=C.AGENT_PORTS["cmma_ddqn"])
    a = ap.parse_args()
    serve(CMMADDQN(a.out, a.seed), a.port)


if __name__ == "__main__":
    main()
