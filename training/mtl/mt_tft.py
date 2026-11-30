"""MT-EUA-TFT: Temporal Fusion Transformer backbone with three task heads."""
from mtl.tft_layers import tft_backbone

NAME = "mt_tft"
FLAT_INPUT = False


def search_space(trial):
    return {"units": trial.suggest_categorical("units", [32, 64, 128]),
            "heads": trial.suggest_categorical("heads", [2, 4])}


def backbone(x, hp):
    return tft_backbone(x, hp.get("units", 64), hp.get("heads", 4), hp.get("dropout", 0.2))
