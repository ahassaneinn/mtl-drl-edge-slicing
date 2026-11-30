"""SOTA baseline: DSAM -- Dual Sequence Attention Model (Jiaxin et al., 2024),
re-implemented on the shared protocol. One attention encoder reads the user's
causal history of completed outcomes, a second attends from every candidate
server to that history; a policy head scores (candidate, slice). Trained online
with REINFORCE and an EMA baseline, with the shared
reward and NO warm start from historical labels."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import config as C
import drl.common as dc
from drl.common import BaseAgent, build_state, serve, slices_for

H_FEATS = 4
LR, ENTROPY, BASE_EMA = 1e-4, 0.01, 0.95


def policy_net(state_dim, n_slices, d=64):
    import tensorflow as tf
    M, G, Cd = C.MAX_CANDIDATES, dc.GLOBAL_DIM, dc.CAND_DIM
    inp = tf.keras.Input((state_dim + C.SEQ_LEN * H_FEATS,))
    g = tf.keras.layers.Lambda(lambda t: t[:, :G])(inp)
    c = tf.keras.layers.Reshape((M, Cd))(tf.keras.layers.Lambda(lambda t: t[:, G:G + M * Cd])(inp))
    h = tf.keras.layers.Reshape((C.SEQ_LEN, H_FEATS))(tf.keras.layers.Lambda(lambda t: t[:, state_dim:])(inp))
    hs = tf.keras.layers.Dense(d)(h)
    hs = tf.keras.layers.LayerNormalization()(hs + tf.keras.layers.MultiHeadAttention(4, d // 4)(hs, hs))
    cs = tf.keras.layers.Dense(d)(tf.keras.layers.Concatenate()([c, tf.keras.layers.RepeatVector(M)(
        tf.keras.layers.Dense(d, activation="relu")(g))]))
    cs = tf.keras.layers.LayerNormalization()(cs + tf.keras.layers.MultiHeadAttention(4, d // 4)(cs, hs))
    logits = tf.keras.layers.Dense(n_slices)(tf.keras.layers.Dense(d, activation="relu")(cs))
    return tf.keras.Model(inp, tf.keras.layers.Reshape((M * n_slices,))(logits))


class DSAM(BaseAgent):
    name = "dsam"
    learns = True

    def __init__(self, out_dir, seed):
        import tensorflow as tf
        super().__init__(out_dir, seed)
        self.sdim = dc.GLOBAL_DIM + C.MAX_CANDIDATES * dc.CAND_DIM
        self.nets = {f: policy_net(self.sdim, len(slices_for(f))) for f in ("video", "gaming")}
        self.opt = {f: tf.keras.optimizers.Adam(LR, clipnorm=1.0) for f in self.nets}
        self.buf = {f: [] for f in self.nets}
        self.base = {f: 0.0 for f in self.nets}

    def _hist(self, key):
        rows = list(self.history.rows.get(key, []))[-C.SEQ_LEN:]
        h = np.zeros((C.SEQ_LEN, H_FEATS), np.float32)
        for i, r in enumerate(rows):
            h[C.SEQ_LEN - len(rows) + i] = [r["len_bytes"] * 8 / 1e6 / 40, r["rtt_ms"] / 150,
                                            r["thr_mbps"] / 40, 1.0]
        return np.clip(h, -5, 5)

    def decide(self, msg):
        fam = C.family(msg["service"])
        st, n = build_state(msg, self.stats)
        x = np.concatenate([st, self._hist((str(msg["user"]), msg["service"])).ravel()])
        K = len(slices_for(fam))
        logits = self.nets[fam](x[None], training=False).numpy()[0]
        logits[n * K:] = -1e9
        if self.training:
            p = np.exp(logits - logits.max())
            p /= p.sum()
            a = int(self.rng.choice(len(p), p=p))
        else:
            a = int(logits.argmax())
        ci, si = divmod(a, K)
        return int(msg["candidates"][ci]["server_id"]), slices_for(fam)[si], x, a, n

    def store(self, p, done):
        self.buf[p.fam].append((p.state, p.action, p.n_cand, p.outcome["_reward"]))

    def learn(self, steps):
        import tensorflow as tf
        out = {}
        for fam, buf in self.buf.items():
            if len(buf) < 64:
                continue
            K = len(slices_for(fam))
            x = np.stack([b[0] for b in buf]); a = np.array([b[1] for b in buf])
            n = np.array([b[2] for b in buf]); r = np.array([b[3] for b in buf], np.float32)
            mask = (np.arange(C.MAX_CANDIDATES * K) // K)[None, :] < n[:, None]
            for i in range(0, len(buf), 1024):
                sl = slice(i, i + 1024)
                adv = r[sl] - self.base[fam]
                with tf.GradientTape() as tape:
                    lg = tf.where(mask[sl], self.nets[fam](x[sl], training=True), -1e9)
                    logp = tf.nn.log_softmax(lg)
                    pa = tf.gather(logp, a[sl][:, None], batch_dims=1)[:, 0]
                    ent = -tf.reduce_sum(tf.exp(logp) * tf.where(mask[sl], logp, 0.0), axis=1)
                    loss = -tf.reduce_mean(pa * adv) - ENTROPY * tf.reduce_mean(ent)
                g = tape.gradient(loss, self.nets[fam].trainable_variables)
                self.opt[fam].apply_gradients(zip(g, self.nets[fam].trainable_variables))
                self.base[fam] = BASE_EMA * self.base[fam] + (1 - BASE_EMA) * float(r[sl].mean())
            out[f"learn_{fam}_loss"] = float(loss)
            self.buf[fam] = []
        self.ep_log.update(out)
        return out

    def save(self):
        for fam, net in self.nets.items():
            net.save_weights(self.out_dir / f"{fam}_policy.weights.h5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=C.SEEDS[0])
    ap.add_argument("--out", type=Path, default=C.OUTPUT_DIR / "drl")
    ap.add_argument("--port", type=int, default=C.AGENT_PORTS["dsam"])
    a = ap.parse_args()
    serve(DSAM(a.out, a.seed), a.port)


if __name__ == "__main__":
    main()
