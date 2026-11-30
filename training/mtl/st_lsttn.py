"""SOTA baseline: LSTTN (Luo et al., 2024) adapted to 60-step windows, trained as
three separate single-task models. Subseries tokens -> Transformer, then long-term
trend (dilated convolutions), periodicity (attention to earlier subseries) and
short-term trend (last subseries) extractors, fused."""
import tensorflow as tf

from common.custom_layers import auto_config

from mtl.blocks import encoder_block

NAME = "st_lsttn"
FLAT_INPUT = False
SINGLE_TASK = True


def search_space(trial):
    return {"d_model": trial.suggest_categorical("d_model", [32, 64, 128]),
            "subseries": trial.suggest_categorical("subseries", [10, 12, 15]),
            "ff_dim": trial.suggest_categorical("ff_dim", [64, 128, 256])}


@auto_config
class _Slice(tf.keras.layers.Layer):
    def __init__(self, start, stop, **kw):
        super().__init__(**kw)
        self.start, self.stop = start, stop

    def call(self, x):
        return x[:, self.start:self.stop, :]


@auto_config
class _LearnablePositions(tf.keras.layers.Layer):
    def build(self, shape):
        self.w = self.add_weight(name="pos", shape=(int(shape[1]), int(shape[2])), initializer="glorot_uniform")

    def call(self, x):
        return x + self.w[None]


def backbone(x, hp):
    d, sl = hp.get("d_model", 64), hp.get("subseries", 15)
    n = int(x.shape[1]) // sl
    h = tf.keras.layers.Dense(d)(_Slice(int(x.shape[1]) - n * sl, None)(x))
    tok = tf.keras.layers.Reshape((n, sl, d))(h)
    tok = tf.keras.layers.TimeDistributed(tf.keras.layers.GlobalAveragePooling1D())(tok)
    tok = encoder_block(_LearnablePositions()(tok), d, 4, hp.get("ff_dim", 128), hp.get("dropout", 0.2))
    long = tf.keras.layers.Conv1D(32, 3, padding="causal", dilation_rate=1, activation="gelu")(tok)
    long = tf.keras.layers.Conv1D(32, 3, padding="causal", dilation_rate=2, activation="gelu")(long)
    long = tf.keras.layers.GlobalAveragePooling1D()(long)
    periodic = tf.keras.layers.Attention()([_Slice(n - 1, n)(tok), _Slice(0, n - 1)(tok)])
    periodic = tf.keras.layers.Dense(32, activation="gelu")(tf.keras.layers.Flatten()(periodic))
    short = _Slice(int(x.shape[1]) - sl, None)(x)
    short = tf.keras.layers.Conv1D(64, 3, padding="causal", activation="relu")(short)
    short = tf.keras.layers.Conv1D(64, 3, padding="causal", dilation_rate=2, activation="relu")(short)
    short = tf.keras.layers.GlobalAveragePooling1D()(short)
    return tf.keras.layers.Concatenate()([long, periodic, short])
