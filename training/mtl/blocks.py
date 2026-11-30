"""Layers shared by the attention-based backbones."""
import numpy as np
import tensorflow as tf

from common.custom_layers import auto_config

# The FFT layers below compute their real FFTs as matrix products with fixed cos/sin matrices.
# This gives the same result as tf.signal.rfft/irfft (checked to ~1e-6 in float32) but exports to
# plain ONNX MatMul ops: tf2onnx 1.12 leaves tf.signal.rfft as an "RFFT" node that onnxruntime
# cannot load. USE_FFT = True restores the tf.signal path (used only to check equivalence).
USE_FFT = False


def _rfft_mats(length, n_freq):
    t = np.arange(length)[:, None]
    f = np.arange(n_freq)[None, :]
    a = 2 * np.pi * t * f / length
    return np.cos(a).astype("float32"), np.sin(a).astype("float32")          # (L, F)


def _irfft_mats(n_freq, n_out):
    f = np.arange(n_freq)[:, None]
    n = np.arange(n_out)[None, :]
    w = np.full((n_freq, 1), 2.0)
    w[0] = 1.0
    if n_out % 2 == 0 and n_freq - 1 == n_out // 2:
        w[n_freq - 1] = 1.0
    a = 2 * np.pi * f * n / n_out
    return (w * np.cos(a) / n_out).astype("float32"), (-w * np.sin(a) / n_out).astype("float32")   # (F, N)


def sinusoidal_positions(length, d_model):
    pos = np.arange(length)[:, None]
    i = np.arange(d_model)[None, :]
    angle = pos / np.power(10000, (2 * (i // 2)) / d_model)
    pe = np.where(i % 2 == 0, np.sin(angle), np.cos(angle)).astype("float32")
    return tf.constant(pe[None, ...])


@auto_config
class AddPositional(tf.keras.layers.Layer):
    """Adds fixed sinusoidal positions (a layer, so it works in Keras 2 and Keras 3)."""

    def build(self, shape):
        self.pe = sinusoidal_positions(int(shape[1]), int(shape[2]))

    def call(self, x):
        return x + self.pe


def ffn(x, d_model, ff_dim, dropout):
    h = tf.keras.layers.Dense(ff_dim, activation="gelu")(x)
    h = tf.keras.layers.Dropout(dropout)(h)
    return tf.keras.layers.Dense(d_model)(h)


def encoder_block(x, d_model, heads, ff_dim, dropout, mixer=None):
    """Pre-norm encoder block. `mixer(h)` replaces self-attention when given
    (Auto-Correlation for Autoformer, Fourier block for FEDformer)."""
    h = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x)
    if mixer is None:
        h = tf.keras.layers.MultiHeadAttention(heads, d_model // heads, dropout=dropout)(h, h)
    else:
        h = mixer(h)
    x = x + tf.keras.layers.Dropout(dropout)(h)
    h = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x)
    return x + tf.keras.layers.Dropout(dropout)(ffn(h, d_model, ff_dim, dropout))


@auto_config
class SeriesDecomposition(tf.keras.layers.Layer):
    """Moving-average trend / seasonal split (Autoformer, FEDformer)."""

    def __init__(self, kernel=25, **kw):
        super().__init__(**kw)
        self.pool = tf.keras.layers.AveragePooling1D(kernel, strides=1, padding="same")

    def call(self, x):
        trend = self.pool(x)
        return x - trend, trend


@auto_config
class AutoCorrelation(tf.keras.layers.Layer):
    """Autoformer Auto-Correlation (Wu et al., NeurIPS 2021): period-based
    dependencies found with FFT, aggregated by time-delay roll of the values."""

    def __init__(self, d_model, top_k=3, **kw):
        super().__init__(**kw)
        self.q = tf.keras.layers.Dense(d_model)
        self.k = tf.keras.layers.Dense(d_model)
        self.v = tf.keras.layers.Dense(d_model)
        self.o = tf.keras.layers.Dense(d_model)
        self.top_k = top_k

    def call(self, x):
        q, k, v = self.q(x), self.k(x), self.v(x)
        if USE_FFT:
            qf = tf.signal.rfft(tf.transpose(q, [0, 2, 1]))
            kf = tf.signal.rfft(tf.transpose(k, [0, 2, 1]))
            corr = tf.signal.irfft(qf * tf.math.conj(kf))          # (B, D, L)
        else:
            L = int(q.shape[1])
            F = L // 2 + 1
            c, s = _rfft_mats(L, F)
            ci, si = _irfft_mats(F, 2 * (F - 1))                  # irfft default length, as above
            qt, kt = tf.transpose(q, [0, 2, 1]), tf.transpose(k, [0, 2, 1])
            qr, qi = tf.matmul(qt, c), -tf.matmul(qt, s)
            kr, ki = tf.matmul(kt, c), -tf.matmul(kt, s)
            pr, pi = qr * kr + qi * ki, qi * kr - qr * ki          # q_f * conj(k_f)
            corr = tf.matmul(pr, ci) + tf.matmul(pi, si)          # (B, D, L)
        score = tf.reduce_mean(corr, axis=1)                      # (B, L)
        w, lag = tf.math.top_k(score, k=self.top_k)               # (B, K)
        w = tf.nn.softmax(w, axis=-1)
        length = tf.shape(v)[1]
        idx = (tf.range(length)[None, None, :] + lag[:, :, None]) % length   # (B, K, L)
        rolled = tf.gather(v, idx, batch_dims=1)                  # (B, K, L, D)
        agg = tf.reduce_sum(rolled * w[:, :, None, None], axis=1)
        return self.o(agg)


@auto_config
class FourierBlock(tf.keras.layers.Layer):
    """FEDformer Frequency Enhanced Block (Zhou et al., ICML 2022): learnable complex
    weights on a fixed subset of Fourier modes."""

    def __init__(self, d_model, seq_len, modes=16, seed=0, **kw):
        super().__init__(**kw)
        n_freq = seq_len // 2 + 1
        rng = np.random.default_rng(seed)
        self._index_np = np.sort(rng.choice(n_freq, min(modes, n_freq), replace=False))
        self.index = tf.constant(self._index_np, tf.int32)
        self.n_freq = n_freq
        self.seq_len = seq_len
        self.d_model = d_model

    def build(self, shape):
        m = int(self.index.shape[0])
        self.wr = self.add_weight(name="wr", shape=(m, self.d_model), initializer="glorot_uniform")
        self.wi = self.add_weight(name="wi", shape=(m, self.d_model), initializer="glorot_uniform")

    def call(self, x):
        if not USE_FFT:
            idx = self._index_np
            c, s = _rfft_mats(self.seq_len, self.n_freq)
            ci, si = _irfft_mats(self.n_freq, self.seq_len)
            xt = tf.transpose(x, [0, 2, 1])                       # (B, D, L)
            sr, si_ = tf.matmul(xt, c[:, idx]), -tf.matmul(xt, s[:, idx])   # selected modes (B, D, M)
            wr, wi = tf.transpose(self.wr)[None], tf.transpose(self.wi)[None]
            outr, outi = sr * wr - si_ * wi, sr * wi + si_ * wr
            y = tf.matmul(outr, ci[idx]) + tf.matmul(outi, si[idx])        # other modes are zero
            return tf.transpose(y, [0, 2, 1])
        xf = tf.signal.rfft(tf.transpose(x, [0, 2, 1]))           # (B, D, F)
        sel = tf.gather(xf, self.index, axis=2)                   # (B, D, M)
        w = tf.complex(tf.transpose(self.wr), tf.transpose(self.wi))[None]   # (1, D, M)
        out = sel * w
        full = tf.scatter_nd(self.index[:, None], tf.transpose(out, [2, 0, 1]),
                             tf.stack([self.n_freq, tf.shape(x)[0], self.d_model]))
        y = tf.signal.irfft(tf.transpose(full, [1, 2, 0]), fft_length=[tf.shape(x)[1]])
        return tf.transpose(y, [0, 2, 1])
