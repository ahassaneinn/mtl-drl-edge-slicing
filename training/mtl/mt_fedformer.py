"""MT-EUA-FEDformer: series decomposition + Frequency Enhanced Block."""
import tensorflow as tf

from mtl.blocks import FourierBlock, SeriesDecomposition, encoder_block

NAME = "mt_fedformer"
FLAT_INPUT = False
ONNX_OPSET = 17


def search_space(trial):
    return {"d_model": trial.suggest_categorical("d_model", [32, 64, 128]),
            "ff_dim": trial.suggest_categorical("ff_dim", [64, 128, 256]),
            "blocks": trial.suggest_int("blocks", 1, 2),
            "modes": trial.suggest_categorical("modes", [8, 16, 31]),
            "ma_kernel": trial.suggest_categorical("ma_kernel", [7, 13, 25])}


def backbone(x, hp):
    d = hp.get("d_model", 64)
    seasonal, trend = SeriesDecomposition(hp.get("ma_kernel", 25))(x)
    h = tf.keras.layers.Dense(d)(seasonal)
    for b in range(hp.get("blocks", 1)):
        h = encoder_block(h, d, 1, hp.get("ff_dim", 128), hp.get("dropout", 0.1),
                          mixer=FourierBlock(d, x.shape[1], hp.get("modes", 16), seed=b))
        h, _ = SeriesDecomposition(hp.get("ma_kernel", 25))(h)
    t = tf.keras.layers.Dense(d)(trend)
    return tf.keras.layers.GlobalAveragePooling1D()(h + t)
