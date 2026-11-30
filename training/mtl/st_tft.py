"""SOTA baseline: TFT for mobile traffic prediction (Kougioumtzidis et al., 2025),
trained as three separate single-task models. Search space centred on the paper's
settings (1 LSTM layer, hidden 64, 4 heads, dropout 0.2)."""
from mtl.tft_layers import tft_backbone

NAME = "st_tft"
FLAT_INPUT = False
SINGLE_TASK = True


def search_space(trial):
    return {"units": trial.suggest_categorical("units", [32, 64, 128]),
            "heads": trial.suggest_categorical("heads", [2, 4])}


def backbone(x, hp):
    return tft_backbone(x, hp.get("units", 64), hp.get("heads", 4), hp.get("dropout", 0.2))
