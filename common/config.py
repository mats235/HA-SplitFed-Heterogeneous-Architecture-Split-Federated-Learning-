"""
config.py — Central configuration for HA-SplitFed
All hyperparameters, dataset settings, and architecture configs in one place.
"""

import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))

# ── Network ───────────────────────────────────────────────────────────────────
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 9000
CLIENT_CONNECT_RETRIES = 15
CLIENT_RETRY_WAIT = 3

# ── Training ──────────────────────────────────────────────────────────────────
NUM_ROUNDS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.0003
FEDPROX_MU = 0.01

# ── Data ──────────────────────────────────────────────────────────────────────
DIRICHLET_ALPHA = 0.5
DATA_DIR = _os.path.join(_ROOT, "data")

# ── Architecture ──────────────────────────────────────────────────────────────
SHARED_EMBEDDING_DIM = 128
NUM_CLASSES = 10

# ── UCB dynamic cut layer ─────────────────────────────────────────────────────
UCB_EXPLORATION_C = 0.0
PROFILE_ROUNDS = 5
MAX_CUT_LAYERS = {
    "resnet":    3,
    "mobilenet": 3,
    "simplecnn": 2,
}

# ── Client definitions ────────────────────────────────────────────────────────
CLIENT_CONFIGS = {
    0: {"dataset": "cifar10", "arch": "resnet",    "speed": "fast",   "alpha": 0.5},
    1: {"dataset": "mnist",   "arch": "simplecnn", "speed": "slow",   "alpha": 0.3},
    2: {"dataset": "svhn",    "arch": "mobilenet", "speed": "medium", "alpha": 0.5},
}

STRAGGLER_DELAYS = {
    "fast":   0.0,
    "medium": 0.05,
    "slow":   0.15,
}

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_DIR = _os.path.join(_ROOT, "logs")
SAVE_EVERY_N_ROUNDS = 5
