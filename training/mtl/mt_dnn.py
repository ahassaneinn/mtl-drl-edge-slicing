"""MT-EUA-DNN: feed-forward multitask model on the most recent observation only."""
import tensorflow as tf

NAME = "mt_dnn"
FLAT_INPUT = True


def search_space(trial):
    return {"units1": trial.suggest_categorical("units1", [64, 128, 256]),
            "units2": trial.suggest_categorical("units2", [32, 64, 128]),
            "layers": trial.suggest_int("layers", 2, 4)}


def backbone(x, hp):
    h = x
    for i in range(hp.get("layers", 2)):
        h = tf.keras.layers.Dense(hp.get("units1", 128) if i == 0 else hp.get("units2", 64),
                                  activation="gelu")(h)
        h = tf.keras.layers.LayerNormalization()(h)
    return h
