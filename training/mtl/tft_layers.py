"""Temporal Fusion Transformer layers (Lim et al., 2021), shared by MT-EUA-TFT and
the single-task TFT baseline of Kougioumtzidis et al. (2025)."""
import tensorflow as tf

from common.custom_layers import auto_config


@auto_config
class GRN(tf.keras.layers.Layer):
    def __init__(self, units, dropout=0.2, **kw):
        super().__init__(**kw)
        self.units, self.dropout = units, dropout
        self.d_in = tf.keras.layers.Dense(units)
        self.d_ctx = tf.keras.layers.Dense(units, use_bias=False)
        self.d_hid = tf.keras.layers.Dense(units)
        self.drop = tf.keras.layers.Dropout(dropout)
        self.gate = tf.keras.layers.Dense(units * 2)
        self.norm = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.skip = None

    def build(self, shape):
        x_shape = shape[0] if isinstance(shape, (list, tuple)) and isinstance(shape[0], (list, tuple)) else shape
        if int(x_shape[-1]) != self.units:
            self.skip = tf.keras.layers.Dense(self.units)

    def call(self, inputs, training=None):
        x, ctx = (inputs if isinstance(inputs, (list, tuple)) else (inputs, None))
        res = x if self.skip is None else self.skip(x)
        h = self.d_in(x)
        if ctx is not None:
            h = h + self.d_ctx(ctx)
        h = self.drop(self.d_hid(tf.nn.elu(h)), training=training)
        v, g = tf.split(self.gate(h), 2, axis=-1)
        return self.norm(res + v * tf.sigmoid(g))


@auto_config
class VariableSelection(tf.keras.layers.Layer):
    def __init__(self, n_features, units, dropout=0.2, **kw):
        super().__init__(**kw)
        self.n = n_features
        self.grns = [GRN(units, dropout) for _ in range(n_features)]
        self.w_grn = GRN(units, dropout)
        self.w_out = tf.keras.layers.Dense(n_features)

    def call(self, x, training=None):
        per = tf.stack([self.grns[i](x[:, :, i:i + 1], training=training) for i in range(self.n)], axis=2)
        w = tf.nn.softmax(self.w_out(self.w_grn(x, training=training)), axis=-1)
        return tf.reduce_sum(per * w[..., None], axis=2)


@auto_config
class CausalSelfAttention(tf.keras.layers.Layer):
    def __init__(self, units, heads, dropout, **kw):
        super().__init__(**kw)
        self.mha = tf.keras.layers.MultiHeadAttention(heads, units // heads, dropout=dropout)

    def call(self, x):
        t = tf.shape(x)[1]
        causal = tf.cast(tf.linalg.band_part(tf.ones((t, t)), -1, 0), tf.bool)   # (T, T) lower triangle
        mask = tf.tile(causal[None], [tf.shape(x)[0], 1, 1])
        return self.mha(x, x, attention_mask=mask)


@auto_config
class RepeatStatic(tf.keras.layers.Layer):
    def call(self, inputs):
        static, seq = inputs
        return tf.repeat(static[:, None, :], tf.shape(seq)[1], axis=1)


def tft_backbone(x, units=64, heads=4, dropout=0.2):
    sel = VariableSelection(int(x.shape[-1]), units, dropout)(x)
    static = GRN(units, dropout)(tf.keras.layers.GlobalAveragePooling1D()(sel))
    lstm = tf.keras.layers.LSTM(units, return_sequences=True, dropout=dropout)(sel)
    enriched = GRN(units, dropout)(tf.keras.layers.Concatenate()([lstm, RepeatStatic()([static, lstm])]))
    att = CausalSelfAttention(units, heads, dropout)(enriched)
    h = tf.keras.layers.LayerNormalization(epsilon=1e-6)(enriched + tf.keras.layers.Dropout(dropout)(att))
    h = GRN(units, dropout)(h)
    return tf.keras.layers.Lambda(lambda t: t[:, -1, :])(h)     # last (most recent) position
