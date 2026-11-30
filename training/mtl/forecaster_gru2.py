"""Stage 2 baseline forecaster: two-task GRU predicting
next-step demand and RTT, used by MTL-JDDQN. Trained on leak-free next-step
windows through the shared trainer (no server head)."""
import tensorflow as tf

NAME = "forecaster_gru2"
FLAT_INPUT = False
TASKS = ("len", "rtt")


def search_space(trial):
    return {"units1": trial.suggest_categorical("units1", [64, 128]),
            "units2": trial.suggest_categorical("units2", [32, 64])}


def backbone(x, hp):
    h = tf.keras.layers.GRU(hp.get("units1", 128), return_sequences=True)(x)
    h = tf.keras.layers.LayerNormalization()(h)
    return tf.keras.layers.GRU(hp.get("units2", 64))(h)
