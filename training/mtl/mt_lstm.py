"""MT-EUA-LSTM: two stacked LSTM layers with layer normalisation."""
import tensorflow as tf

NAME = "mt_lstm"
FLAT_INPUT = False


def search_space(trial):
    return {"units1": trial.suggest_categorical("units1", [64, 128, 192]),
            "units2": trial.suggest_categorical("units2", [32, 64, 128])}


def backbone(x, hp):
    h = tf.keras.layers.LSTM(hp.get("units1", 128), return_sequences=True)(x)
    h = tf.keras.layers.LayerNormalization()(h)
    return tf.keras.layers.LSTM(hp.get("units2", 64))(h)
