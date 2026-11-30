"""NOVEL: CR-BDDQN -- Conformal-Risk constrained, candidate-factorised Branching
Dueling Double DQN for joint edge-server and slice orchestration.

Problem (CMDP, one per service family f):
    max_pi  E[ sum_t gamma^t r_t ]   s.t.   E[ 1{SLA violated at t} ] <= delta_f
solved by Lagrangian primal-dual learning:
    a_t = argmax_a  Q_r(s,a) - lambda_f * Q_c(s,a)          (primal, DDQN on both critics)
    lambda_f <- max(0, lambda_f + eta * (violation_rate_f - delta_f))   (dual, per episode)

What is new relative to SafeSlicing / SafeSlice (Lagrangian or shielded slicing),
BDQ-based server/slice deployment, and forecasting-aided DRL slicing:
  1. Candidate-factorised dueling heads: Q(s,(i,k)) = V(s) + A_srv(s,i) + A_slc(s,i,k),
     with one shared encoder applied to every candidate server, so the joint
     server x slice action scales linearly with the number of candidates and the
     slice advantage is conditioned on the chosen server.
  2. A conformal safety shield driven by the SDF-MTL forecaster: video slices
     below the conformally calibrated demand bound, and gaming candidates whose
     calibrated RTT bound exceeds the SLA threshold, are masked; adaptive
     conformal inference keeps the bound's coverage on the live simulation.
  3. Forecast quantiles and the forecaster's next-server probabilities enter the
     non-oracle state, so forecasting supplies information the agent cannot
     otherwise observe.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import config as C
import drl.common as dc
from common.conformal import AdaptiveConformal, SplitConformalUpper
from drl.common import BaseAgent, Replay, build_state, epsilon, serve, slices_for
from drl.forecast_client import ForecastClient

SPLIT_DIR = C.ARTIFACTS_DIR / "split"


def sdf_dir(seed: int):
    """SDF-MTL model + conformal calibration trained on Windows with the same seed."""
    return C.ARTIFACTS_DIR / "mtl" / "sdf_mtl" / f"seed{seed}"
EXTRA_G, EXTRA_C = 5, 3
LAMBDA_LR = 2.0


def factorised_q(n_global: int, cand_dim: int, n_slices: int, units: int = 128):
    """Returns a model mapping the flat state to (Q_r, Q_c), each (M, K) flattened."""
    import tensorflow as tf
    M = C.MAX_CANDIDATES
    s = tf.keras.Input((n_global + M * cand_dim,))
    g = tf.keras.layers.Lambda(lambda t: t[:, :n_global])(s)
    c = tf.keras.layers.Reshape((M, cand_dim))(tf.keras.layers.Lambda(lambda t: t[:, n_global:])(s))
    eg = tf.keras.layers.Dense(units, activation="relu")(g)
    eg = tf.keras.layers.LayerNormalization()(tf.keras.layers.Dense(units, activation="relu")(eg))
    egm = tf.keras.layers.RepeatVector(M)(eg)
    ec = tf.keras.layers.Dense(units, activation="relu")(tf.keras.layers.Concatenate()([c, egm]))
    ec = tf.keras.layers.Dense(units, activation="relu")(ec)               # shared over candidates

    def head(prefix):
        v = tf.keras.layers.Dense(1, name=f"{prefix}_v")(eg)                 # (B,1)
        a_srv = tf.keras.layers.Dense(1, name=f"{prefix}_asrv")(ec)          # (B,M,1)
        a_slc = tf.keras.layers.Dense(n_slices, name=f"{prefix}_aslc")(ec)   # (B,M,K)

        class Combine(tf.keras.layers.Layer):
            def call(self, x):
                v, a1, a2 = x
                a2 = a2 - tf.reduce_mean(a2, axis=-1, keepdims=True)
                a1 = a1 - tf.reduce_mean(a1, axis=1, keepdims=True)
                q = v[:, :, None] + a1 + a2
                return tf.reshape(q, [-1, M * n_slices])
        return Combine(name=f"{prefix}_q")([v, a_srv, a_slc])
    return tf.keras.Model(s, [head("r"), head("c")])


class Critic:
    def __init__(self, n_global, cand_dim, n_slices, seed):
        import tensorflow as tf
        self.K = n_slices
        self.A = C.MAX_CANDIDATES * n_slices
        self.online = factorised_q(n_global, cand_dim, n_slices)
        self.target = factorised_q(n_global, cand_dim, n_slices)
        self.target.set_weights(self.online.get_weights())
        self.opt = tf.keras.optimizers.Adam(1e-4, clipnorm=10.0)
        self.huber = tf.keras.losses.Huber()
        self.replay = Replay(C.REPLAY_CAPACITY, n_global + C.MAX_CANDIDATES * cand_dim, seed, cost=True)
        self.steps = 0
        self.decisions = 0

    def valid(self, n):
        return (np.arange(self.A) // self.K)[None, :] < np.asarray(n).reshape(-1, 1)

    def learn(self, steps, lam):
        import tensorflow as tf
        if self.replay.size < 2048:
            return {}
        out = []
        for _ in range(steps):
            s, a, r, s2, d, n2, c = self.replay.sample(C.DRL_BATCH)
            qr2, qc2 = (t.numpy() for t in self.online(s2, training=False))
            a2 = np.where(self.valid(n2), qr2 - lam * qc2, -1e9).argmax(1)
            tr, tc = (t.numpy() for t in self.target(s2, training=False))
            idx = np.arange(len(a2))
            yr = (r + C.GAMMA * (1 - d) * tr[idx, a2]).astype(np.float32)
            yc = (c + C.GAMMA * (1 - d) * tc[idx, a2]).astype(np.float32)
            with tf.GradientTape() as tape:
                qr, qc = self.online(s, training=True)
                loss = (self.huber(yr, tf.gather(qr, a[:, None], batch_dims=1)[:, 0])
                        + self.huber(yc, tf.gather(qc, a[:, None], batch_dims=1)[:, 0]))
            g = tape.gradient(loss, self.online.trainable_variables)
            self.opt.apply_gradients(zip(g, self.online.trainable_variables))
            self.steps += 1
            if self.steps % C.TARGET_SYNC == 0:
                self.target.set_weights(self.online.get_weights())
            out.append(float(loss))
        return {"loss": float(np.mean(out))}


class CRBDDQN(BaseAgent):
    name = "cr_bddqn"
    learns = True

    def __init__(self, out_dir, seed, use_shield=True, use_forecast=True, name=None):
        if name:
            self.name = name
        super().__init__(out_dir, seed)
        self.use_shield, self.use_forecast = use_shield, use_forecast
        ng = dc.GLOBAL_DIM + EXTRA_G
        cd = dc.CAND_DIM + EXTRA_C
        self.critics = {f: Critic(ng, cd, len(slices_for(f)), seed + i) for i, f in enumerate(("video", "gaming"))}
        self.lam = {"video": 0.0, "gaming": 0.0}
        d = sdf_dir(seed)
        self.fc = ForecastClient(d / "model.keras", SPLIT_DIR, quantile=True) if use_forecast else None
        cal_d = SplitConformalUpper.load(d / "conformal_demand.json") if use_forecast else None
        cal_r = SplitConformalUpper.load(d / "conformal_rtt.json") if use_forecast else None
        self.aci = {"video": AdaptiveConformal(C.CONFORMAL_ALPHA["video"],
                                               init_offset=cal_d.offset.get("video", 0) if cal_d else 0),
                    "gaming": AdaptiveConformal(C.CONFORMAL_ALPHA["gaming"],
                                                init_offset=cal_r.offset.get("gaming", 0) if cal_r else 0)}
        # calibrates the per-candidate RTT estimate (EWMA or geographic) used by the gaming shield
        self.aci_srv = AdaptiveConformal(C.CONFORMAL_ALPHA["gaming"])
        self.server_index = {}
        idx_path = SPLIT_DIR / "server_index.json"
        if idx_path.exists():
            import json
            ip_to_i = json.loads(idx_path.read_text())
            self.server_index = ip_to_i

    # ---------------------------------------------------------------------
    def _forecast(self, msg):
        if self.fc is None:
            return None
        key = (str(msg["user"]), msg["service"])
        return self.fc.predict(self.history.rows.get(key, []), msg["service"])

    def decide(self, msg):
        fam = C.family(msg["service"])
        crit = self.critics[fam]
        pred = self._forecast(msg)
        cands = msg["candidates"][: C.MAX_CANDIDATES]
        n = len(cands)
        key = (str(msg["user"]), msg["service"])
        hist_server = self.history.servers.get(key, -1)

        if pred is not None:
            d_med, d_up = float(pred["demand_mbps"][0]), float(pred["demand_mbps"][-1]) + self.aci["video"].offset()
            r_med, r_up = float(pred["rtt_ms"][0]), float(pred["rtt_ms"][-1]) + self.aci["gaming"].offset()
            g_extra = [min(d_med / 40, 2), min(d_up / 40, 2), min(r_med / 150, 2), min(r_up / 150, 2), 1.0]
        else:
            d_up, r_up = None, None
            g_extra = [0.0] * 4 + [0.0]
        c_extra = np.zeros((C.MAX_CANDIDATES, EXTRA_C), np.float32)
        rtt_margin = self.aci_srv.offset()
        est_rtt = np.zeros(len(cands))
        for i, c in enumerate(cands):
            p = 0.0
            if pred is not None and "server_proba" in pred and c.get("server_ip") in self.server_index:
                p = float(pred["server_proba"][self.server_index[c["server_ip"]]])
            thr_f, rtt_f, _, seen = self.stats.features(fam, int(c["server_id"]))
            est_rtt[i] = rtt_f * 150.0 if seen else float(c.get("geo_rtt_ms", 0))
            est_rtt_up = est_rtt[i] + rtt_margin
            c_extra[i] = [p, 1.0 if int(c["server_id"]) == hist_server else 0.0, min(est_rtt_up / 150, 2)]
        state, n = build_state(msg, self.stats, g_extra, c_extra)

        mask = crit.valid([n])[0].reshape(C.MAX_CANDIDATES, crit.K).copy()
        if self.use_shield:
            mask &= self._shield(fam, msg["service"], cands, d_up, c_extra)
        if self.training:
            crit.decisions += 1
        if self.training and self.rng.random() < epsilon(crit.decisions):
            flat = np.flatnonzero(mask.ravel())
            a = int(self.rng.choice(flat))
        else:
            qr, qc = (t.numpy()[0] for t in crit.online(state[None], training=False))
            score = np.where(mask.ravel(), qr - self.lam[fam] * qc, -1e9)
            a = int(score.argmax())
        ci, si = divmod(a, crit.K)
        raw_upper = None
        if pred is not None:
            raw_upper = float(pred["demand_mbps"][-1]) if fam == "video" else float(pred["rtt_ms"][-1])
        self._last_pred = (fam, raw_upper, float(est_rtt[ci]))
        return int(cands[ci]["server_id"]), slices_for(fam)[si], state, a, n

    def _shield(self, fam, service, cands, d_up, c_extra):
        K = len(slices_for(fam))
        m = np.zeros((C.MAX_CANDIDATES, K), bool)
        m[: len(cands)] = True
        if fam == "video" and d_up is not None:
            caps = np.array([C.VIDEO_SLICES[s][0] for s in slices_for(fam)])
            ok = caps >= d_up
            if not ok.any():
                ok[-1] = True
            m[: len(cands)] &= ok[None, :]
        if fam == "gaming":
            thr = C.GAMING_RTT_THRESHOLD_MS[service]
            ok_srv = c_extra[: len(cands), 2] * 150 <= thr
            if ok_srv.any():
                m[: len(cands)] &= ok_srv[:, None]
        return m

    def handle(self, msg):
        resp = super().handle(msg)
        if msg["type"] == "choose":
            p = self.traj.by_id.get(int(msg["decision_id"]))
            if p is not None:
                p.forecast = self._last_pred
        return resp

    def on_outcome(self, p, item):
        f = getattr(p, "forecast", None)
        if not f:
            return
        fam, raw_upper, est_rtt = f
        rtt = float(item.get("rtt_ms", 0))
        if raw_upper is not None:
            y = float(item.get("demand_bytes", 0)) * 8 / 1e6 if fam == "video" else rtt
            self.aci[fam].update(y, raw_upper)
        if fam == "gaming" and not item.get("failed", False):
            self.aci_srv.update(rtt, est_rtt)

    def store(self, p, done):
        self.critics[p.fam].replay.add(p.state, p.action, p.outcome["_reward"], p.next_state, float(done),
                                       p.next_n, c=p.outcome["_violation"])

    def learn(self, steps):
        out = {}
        for fam, crit in self.critics.items():
            n = max(self.ep_log[f"{fam}_n"], 1)
            viol = self.ep_log[f"{fam}_violations"] / n
            target = C.ALLOWED_VIOLATION_RATE[fam]
            self.lam[fam] = max(0.0, self.lam[fam] + LAMBDA_LR * (viol - target))   # dual ascent
            for k, v in crit.learn(steps or 4000, self.lam[fam]).items():
                out[f"learn_{fam}_{k}"] = v
            out[f"learn_{fam}_lambda"] = self.lam[fam]
            out[f"learn_{fam}_aci_alpha"] = self.aci[fam].alpha_t
        self.ep_log.update(out)
        return out

    def save(self):
        for fam, crit in self.critics.items():
            crit.online.save(self.out_dir / f"{fam}_critic.keras")
        utils_path = self.out_dir / "lambda.json"
        import json
        utils_path.write_text(json.dumps(self.lam))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=C.SEEDS[0])
    ap.add_argument("--out", type=Path, default=C.OUTPUT_DIR / "drl")
    ap.add_argument("--port", type=int, default=C.AGENT_PORTS["cr_bddqn"])
    ap.add_argument("--no-shield", action="store_true", help="ablation: remove the conformal shield")
    ap.add_argument("--no-forecast", action="store_true", help="ablation: remove SDF-MTL inputs and shield")
    a = ap.parse_args()
    name = "cr_bddqn" + ("_noforecast" if a.no_forecast else "_noshield" if a.no_shield else "")
    agent = CRBDDQN(a.out, a.seed, use_shield=not a.no_shield, use_forecast=not a.no_forecast, name=name)
    serve(agent, a.port)


if __name__ == "__main__":
    main()
