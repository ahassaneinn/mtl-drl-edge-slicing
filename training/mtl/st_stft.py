"""SOTA baseline: STFT (Wang et al., 2024) adapted to 60-step windows, trained as
three separate single-task models: seasonality encoding, temporal tubelet
embedding, token permutator and GLU feed-forward blocks (ONNX-safe version)."""
import tensorflow as tf

from common.custom_layers import auto_config

NAME = "st_stft"
FLAT_INPUT = False
SINGLE_TASK = True


def search_space(trial):
    return {"d_model": trial.suggest_categorical("d_model", [16, 32, 64]),
            "patch_len": trial.suggest_categorical("patch_len", [4, 6, 10]),
            "blocks": trial.suggest_int("blocks", 1, 3)}


@auto_config
class Seasonality(tf.keras.layers.Layer):
    def __init__(self, d, **kw):
        super().__init__(**kw)
        self.pools = [tf.keras.layers.AveragePooling1D(k, 1, padding="same") for k in (3, 5, 9)]
        self.mix = tf.keras.layers.Dense(3, activation="softmax")
        self.ps, self.pr = tf.keras.layers.Dense(d), tf.keras.layers.Dense(d)

    def call(self, x):
        w = self.mix(tf.reduce_mean(x, axis=1))
        seasonal = tf.add_n([w[:, i, None, None] * p(x) for i, p in enumerate(self.pools)])
        return self.ps(seasonal) + self.pr(x - seasonal)


@auto_config
class Tubelets(tf.keras.layers.Layer):
    def __init__(self, patch, stride, d, **kw):
        super().__init__(**kw)
        self.patch, self.stride, self.proj = patch, stride, tf.keras.layers.Dense(d)

    def call(self, x):
        p = tf.signal.frame(x, self.patch, self.stride, axis=1)
        return self.proj(tf.reshape(p, [tf.shape(p)[0], tf.shape(p)[1], p.shape[2] * p.shape[3]]))


@auto_config
class Block(tf.keras.layers.Layer):
    def __init__(self, d, dropout, **kw):
        super().__init__(**kw)
        self.c1 = tf.keras.layers.Conv1D(d, 3, padding="same", activation="gelu")
        self.c2 = tf.keras.layers.Conv1D(d, 5, padding="same", activation="gelu")
        self.gate, self.proj = tf.keras.layers.Dense(d, activation="sigmoid"), tf.keras.layers.Dense(d)
        self.att = tf.keras.layers.MultiHeadAttention(1, d, dropout=dropout)
        self.fc1, self.fc2 = tf.keras.layers.Dense(2 * d), tf.keras.layers.Dense(d)
        self.n1, self.n2, self.n3 = (tf.keras.layers.LayerNormalization(epsilon=1e-6) for _ in range(3))

    def call(self, x):
        x = self.n1(x + self.proj((self.c1(x) + self.c2(x)) * self.gate(x)))
        x = self.n2(x + self.att(x, x))
        a, b = tf.split(self.fc1(x), 2, axis=-1)
        return self.n3(x + self.fc2(tf.nn.gelu(a) * tf.sigmoid(b)))


def backbone(x, hp):
    d, patch = hp.get("d_model", 32), hp.get("patch_len", 6)
    h = Tubelets(patch, max(1, patch // 2), d)(Seasonality(d)(x))
    for _ in range(hp.get("blocks", 1)):
        h = Block(d, hp.get("dropout", 0.2))(h)
    return tf.keras.layers.GlobalAveragePooling1D()(h)
