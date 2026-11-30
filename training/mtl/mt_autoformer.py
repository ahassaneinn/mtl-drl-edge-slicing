"""MT-EUA-Autoformer: series decomposition + Auto-Correlation (replaces the earlier
'Autoformer-style' model, which used ordinary self-attention)."""
import tensorflow as tf

from mtl.blocks import AutoCorrelation, SeriesDecomposition, encoder_block

NAME = "mt_autoformer"
FLAT_INPUT = False
ONNX_OPSET = 17           # FFT ops


def search_space(trial):
    return {"d_model": trial.suggest_categorical("d_model", [32, 64, 128]),
            "ff_dim": trial.suggest_categorical("ff_dim", [64, 128, 256]),
            "blocks": trial.suggest_int("blocks", 1, 2),
            "top_k": trial.suggest_int("top_k", 2, 5),
            "ma_kernel": trial.suggest_categorical("ma_kernel", [7, 13, 25])}


def backbone(x, hp):
    d = hp.get("d_model", 64)
    seasonal, trend = SeriesDecomposition(hp.get("ma_kernel", 25))(x)
    h = tf.keras.layers.Dense(d)(seasonal)
    for _ in range(hp.get("blocks", 1)):
        h = encoder_block(h, d, 1, hp.get("ff_dim", 128), hp.get("dropout", 0.1),
                          mixer=AutoCorrelation(d, hp.get("top_k", 3)))
        h, _ = SeriesDecomposition(hp.get("ma_kernel", 25))(h)
    t = tf.keras.layers.Dense(d)(trend)
    return tf.keras.layers.GlobalAveragePooling1D()(h + t)
