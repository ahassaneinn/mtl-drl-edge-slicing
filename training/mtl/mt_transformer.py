"""MT-EUA-Transformer: vanilla encoder with sinusoidal positional encoding."""
import tensorflow as tf

from mtl.blocks import AddPositional, encoder_block

NAME = "mt_transformer"
FLAT_INPUT = False


def search_space(trial):
    return {"d_model": trial.suggest_categorical("d_model", [32, 64, 128]),
            "heads": trial.suggest_categorical("heads", [2, 4]),
            "ff_dim": trial.suggest_categorical("ff_dim", [64, 128, 256]),
            "blocks": trial.suggest_int("blocks", 1, 3)}


def backbone(x, hp):
    d = hp.get("d_model", 64)
    h = AddPositional()(tf.keras.layers.Dense(d)(x))
    for _ in range(hp.get("blocks", 2)):
        h = encoder_block(h, d, hp.get("heads", 4), hp.get("ff_dim", 128), hp.get("dropout", 0.1))
    return tf.keras.layers.GlobalAveragePooling1D()(h)
