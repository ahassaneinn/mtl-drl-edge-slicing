"""Central configuration (MT-EUA, forecasters, DRL agents).

Every script imports its settings from here, so all models share one data
pipeline, one slice catalogue, one cost/penalty definition and one split.
Edit paths for each machine (Windows for MTL training, Linux for ns-3 + DRL).
"""
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths. This SAME file is used on both machines; paths are chosen by OS.
#   Windows : offline training of the supervised models (training/)
#   Linux   : ns-3 + DRL agents + evaluation (simulation/python/, copied into the ns-3 tree)
# ---------------------------------------------------------------------------
import sys

ROOT = Path(__file__).resolve().parent
ON_WINDOWS = sys.platform.startswith("win")


def _default_dataset(folder: Path, fallback: str = "dataset.csv") -> Path:
    """The single .csv file in `folder` (any name); if there is none or more than one,
    `folder/<fallback>` (then set EDGE_SLICE_DATASET to the file you want)."""
    hits = sorted(folder.glob("*.csv")) if folder.is_dir() else []
    return hits[0] if len(hits) == 1 else folder / fallback


if ON_WINDOWS:
    # Default: the only .csv in <repo>/data/. Override with EDGE_SLICE_DATASET.
    DATASET_CSV = Path(os.environ.get("EDGE_SLICE_DATASET", _default_dataset(ROOT.parent / "data")))
    # Outside the repo (and outside any synced folder such as Dropbox/OneDrive) on purpose:
    # syncing a live SQLite study and thousands of model files can lock or corrupt them
    # mid-run. Override with the EDGE_SLICE_OUTPUT_DIR variable.
    OUTPUT_DIR = Path(os.environ.get("EDGE_SLICE_OUTPUT_DIR", Path.home() / "edge_slice_runs" / "outputs"))
    ARTIFACTS_DIR = OUTPUT_DIR             # (Linux reads a copy of these)
    NS3_DIR = None
else:
    NS3_DIR = ROOT.parent                  # simulation/python is copied to <ns-3 root>/edge_slice
    # setup_vm.sh copies the dataset here as dataset.csv. Override with EDGE_SLICE_DATASET.
    DATASET_CSV = Path(os.environ.get("EDGE_SLICE_DATASET", NS3_DIR / "scratch" / "dataset.csv"))
    ARTIFACTS_DIR = ROOT / "artifacts"     # copy of Windows outputs/split and outputs/mtl
    OUTPUT_DIR = ROOT / "outputs"          # agent logs, ns-3 flow logs, results

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEEDS = [11, 23, 37, 41, 53]           # 5 independent runs for every model / agent

# ---------------------------------------------------------------------------
# Data and split (leak-free)
# ---------------------------------------------------------------------------
SEQ_LEN = 60                           # past observations per window
HORIZON = 1                            # predict the step AFTER the window
SPLIT = (0.70, 0.15, 0.15)             # per-user chronological train/val/test
PURGE_GAP = SEQ_LEN                    # rows dropped between segments (no overlap)
MIN_ROWS_PER_SEGMENT = SEQ_LEN + HORIZON + 1

VIDEO_SERVICES = ("NETFLIX", "YOUTUBE", "PRIME")
GAMING_SERVICES = ("RG-VAL", "RG-LOL", "RG-TFT")
SERVICES = VIDEO_SERVICES + GAMING_SERVICES

# Numeric input features (scaled with train-only statistics). Service is one-hot.
NUMERIC_FEATURES = [
    "LengthLog",            # log1p(bytes in the interval)
    "ARTT",                 # measured RTT (ms)
    "ServerLon", "ServerLat",
    "UserLon", "UserLat",
    "SrcConnectedPeers",
    "SrcTotalBytesLog",     # log1p(source total bytes)
    "tod_sin", "tod_cos",
]

# ---------------------------------------------------------------------------
# Slice catalogue, prices, SLA (single definition for every method)
# ---------------------------------------------------------------------------
VIDEO_SLICES = {            # name: (reserved Mbps, normalized price)
    "VIDEO_1MBPS": (1.0, 0.03),
    "VIDEO_5MBPS": (5.0, 0.06),
    "VIDEO_10MBPS": (10.0, 0.12),
    "VIDEO_20MBPS": (20.0, 0.24),
    "VIDEO_40MBPS": (40.0, 0.48),
}
GAMING_SLICES = {           # name: (latency bound ms, reserved Mbps, normalized price)
    "GAMING_50MS": (50.0, 40.0, 0.48),
    "GAMING_100MS": (100.0, 20.0, 0.24),
    "GAMING_150MS": (150.0, 10.0, 0.12),
}
GAMING_RTT_THRESHOLD_MS = {"RG-VAL": 50.0, "RG-LOL": 100.0, "RG-TFT": 150.0}
# Deployed gaming rule: the game's own class if the predicted RTT is
# within its threshold, otherwise the next cheaper class (the strict class cannot help).
GAMING_OWN_CLASS = {"RG-VAL": "GAMING_50MS", "RG-LOL": "GAMING_100MS", "RG-TFT": "GAMING_150MS"}
GAMING_DOWNGRADE_CLASS = {"RG-VAL": "GAMING_100MS", "RG-LOL": "GAMING_150MS", "RG-TFT": "GAMING_150MS"}
VIDEO_RTT_THRESHOLD_MS = 150.0          # used by the reward only (soft term)
SLA_PENALTY_ETA = 1e-6                  # eta in C_lat = eta * V^2 (V in ms)
ALLOWED_VIOLATION_RATE = {"video": 0.05, "gaming": 0.02}   # CMDP constraint targets
# Evaluation: a video flow violates its SLA when it fails, its RTT exceeds VIDEO_RTT_THRESHOLD_MS,
# or it receives less than 90% of its demand (capped at the largest slice); the same definition
# as drl/common.py::sla_violated. Unmet bandwidth is charged at SHORTFALL_PRICE_FACTOR times the
# price of reserving it (VIDEO_PRICE_PER_MBPS = price of the 40 Mbps slice / 40).
VIDEO_THR_TOLERANCE = 0.9
VIDEO_PRICE_PER_MBPS = 0.48 / 40.0
SHORTFALL_PRICE_FACTOR = 2.0
COST_REFERENCE = "static"               # savings_pct is measured against this method

# ---------------------------------------------------------------------------
# Training budget (identical for every supervised model)
# ---------------------------------------------------------------------------
MAX_EPOCHS = 60
EARLY_STOP_PATIENCE = 6
BATCH_SIZE = 512
BO_TRIALS = 40                          # Bayesian optimization trials per model
BO_SAMPLER = "tpe"                      # "tpe" (Optuna default) or "gp"
BO_EPOCHS = 15                          # shorter budget per BO trial (pruned early)
BO_CHUNK = 10                           # BO trials per fresh Python process (frees memory)
BO_TRAIN_FRACTION = 0.25                # BO trains on 25% of training windows; final runs use 100%
DETERMINISTIC_OPS = False               # True = bit-exact reruns, but some GPU ops then fail

# Authors' custom QoS loss for demand (DeepCog alpha-OMC + over-provisioning slope beta)
CUSTOM_LOSS = {"alpha": 10.0, "eps": 0.01, "beta": 5.0}

# Quantiles predicted by the novel model and the Stage 2 forecaster
QUANTILES = (0.5, 0.9, 0.95)
CONFORMAL_ALPHA = {"video": 0.10, "gaming": 0.05}   # miscoverage per family

# ---------------------------------------------------------------------------
# DRL
# ---------------------------------------------------------------------------
MAX_CANDIDATES = 30
TRAIN_EPISODES = 20
EVAL_EPISODES = 1
GAMMA = 0.9                              # discount along each (user, service) trajectory
REPLAY_CAPACITY = 200_000
DRL_BATCH = 256
TARGET_SYNC = 1_000
EPS_START, EPS_END, EPS_DECAY_DECISIONS = 1.0, 0.05, 1_000_000
AGENT_PORTS = {
    "pure_jddqn": 5057, "mtl_jddqn": 5058, "cr_bddqn": 5059,
    "ucb": 5056, "dsam": 5055, "cmma_ddqn": 5060,
    "heur_nearest": 5061, "heur_least_loaded": 5062, "heur_random": 5063,
}


# ---------------------------------------------------------------------------
# ns-3 scenarios (Linux only; ignored by the Windows training code)
# ---------------------------------------------------------------------------
REPLAY_DIR = OUTPUT_DIR / "replay"          # written by prep_replay.py
RAN_RTT_REF_MS = 10.0                       # RAN + core share of the measured ARTT (operator reference)
TRAIN_WINDOW_HOURS = 1.5                    # each DRL training episode replays one random 1.5-h block of train rows
USER_SCALES = (1, 2, 4)                     # scalability sweep (users cloned x2, x4 on the test rows)
NR_WINDOWS = 3                              # 5G-LENA evaluation: the K busiest test windows ...
NR_WINDOW_MIN = 10                          # ... of this many minutes each
NR_SEEDS = SEEDS[:3]                        # 5G-LENA runs are slow: 3 seeds
NR_METHODS = ["baseline", "static", "mt_gru", "heur_nearest", "heur_least_loaded", "ucb", "cmma_ddqn",
              "pure_jddqn", "mtl_jddqn", "cr_bddqn"]
NS3_COMMON_ARGS = {                         # passed to every orchestrator run (see orchestrator.cc --help)
    "upf": "central",                       # central | edge (local breakout)
    "gnbs": 7, "isd": 200,                  # sites on a hexagonal layout, inter-site distance (m)
}
# 3 gNBs: the busiest test windows have only 3-6 users; with 7 gNBs the background UEs made
# 5G-LENA ~23x slower than real time (3 gNBs: ~5x) and added only neighbour-cell interference
NR_ARGS = {"gnbs": 3, "bandwidth-mhz": 40, "numerology": 1, "bg-ues": 2, "bg-rate-mbps": 10}
DYNAMIC_ARGS = {"bg-load": 0.5, "outage-mtbf-s": 1800, "outage-mttr-s": 120}


def family(service: str) -> str:
    return "video" if service.upper() in VIDEO_SERVICES else "gaming"
