"""Joint server x slice Double DQN core (one network per service family).

Action = candidate_index * n_slices + slice_index, masked to valid candidates.
Double-DQN target, Huber loss, gradient clipping, periodic target sync, discount
along (user, service) trajectories. Used by Pure JDDQN, MTL-JDDQN and as the
client policy of CMMA-DDQN.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

import config as C
from drl.common import Replay, epsilon


def q_network(state_dim: int, action_dim: int, units=(256, 256, 128)):
    import tensorflow as tf
    inp = tf.keras.Input((state_dim,))
    h = inp
    for i, u in enumerate(units):
        h = tf.keras.layers.Dense(u, activation="relu")(h)
        if i == 0:
            h = tf.keras.layers.LayerNormalization()(h)
    return tf.keras.Model(inp, tf.keras.layers.Dense(action_dim)(h))


class JointDDQN:
    def __init__(self, state_dim: int, n_slices: int, seed: int, lr: float = 1e-4):
        import tensorflow as tf
        self.n_slices = n_slices
        self.action_dim = C.MAX_CANDIDATES * n_slices
        self.online = q_network(state_dim, self.action_dim)
        self.target = q_network(state_dim, self.action_dim)
        self.target.set_weights(self.online.get_weights())
        self.opt = tf.keras.optimizers.Adam(lr, clipnorm=10.0)
        self.huber = tf.keras.losses.Huber()
        self.replay = Replay(C.REPLAY_CAPACITY, state_dim, seed)
        self.rng = np.random.default_rng(seed)
        self.decisions = 0
        self.steps = 0

    def mask(self, n_cand: np.ndarray) -> np.ndarray:
        slots = np.arange(self.action_dim) // self.n_slices
        return slots[None, :] < np.asarray(n_cand).reshape(-1, 1)

    def q(self, state: np.ndarray) -> np.ndarray:
        return self.online(state[None], training=False).numpy()[0]

    def act(self, state: np.ndarray, n_cand: int, training: bool) -> int:
        valid = n_cand * self.n_slices
        if training:
            self.decisions += 1
            if self.rng.random() < epsilon(self.decisions):
                return int(self.rng.integers(valid))
        return int(np.argmax(self.q(state)[:valid]))

    def learn(self, steps: int) -> Dict[str, float]:
        import tensorflow as tf
        if self.replay.size < 2048:
            return {}
        losses = []
        for _ in range(steps):
            s, a, r, s2, d, n2, _ = self.replay.sample(C.DRL_BATCH)
            q_next_online = np.where(self.mask(n2), self.online(s2, training=False).numpy(), -1e9)
            a2 = q_next_online.argmax(1)
            q_next = self.target(s2, training=False).numpy()[np.arange(len(a2)), a2]
            y = (r + C.GAMMA * (1 - d) * q_next).astype(np.float32)
            with tf.GradientTape() as tape:
                q_sa = tf.gather(self.online(s, training=True), a[:, None], batch_dims=1)[:, 0]
                loss = self.huber(y, q_sa)
            grads = tape.gradient(loss, self.online.trainable_variables)
            self.opt.apply_gradients(zip(grads, self.online.trainable_variables))
            self.steps += 1
            if self.steps % C.TARGET_SYNC == 0:
                self.target.set_weights(self.online.get_weights())
            losses.append(float(loss))
        return {"loss": float(np.mean(losses)), "epsilon": epsilon(self.decisions)}

    def save(self, path: Path) -> None:
        self.online.save(path)
