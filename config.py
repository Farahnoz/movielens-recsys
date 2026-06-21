"""Configuration for the Movie Recommendation System."""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

DATASET = "ml-100k"
DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
TOP_ITEMS = 300                # keep only top 300 most-rated items

# ── Temporal Windowing ────────────────────────────────────
N_WINDOWS = 4

# ── KNN ───────────────────────────────────────────────────
KNN_IMPUTE_K = 5
SIMILARITY_THRESHOLD = 0.3

# ── GNN (unused but kept for reference) ───────────────────
GNN_HIDDEN_DIM = 64
GNN_OUTPUT_DIM = 64
GNN_DROPOUT = 0.5
GNN_EPOCHS = 15
GNN_LR = 0.001
GAT_HEADS = 4

# ── Autoencoder ───────────────────────────────────────────
AE_BOTTLENECK = 32
AE_EPOCHS = 15
AE_BATCH_SIZE = 128
AE_LR = 0.001

# ── Clustering ────────────────────────────────────────────
N_CLUSTERS = 32

# ── BiLSTM ─────────────────────────────────────────────────
LSTM_HIDDEN = [64, 32]
LSTM_EPOCHS = 50
LSTM_LR = 0.005
LSTM_BATCH_SIZE = 64
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.25
TEMPERATURE = 5.0

# ── Evaluation ────────────────────────────────────────────
RATING_THRESHOLD = 4
TOP_N = 10
DEVICE = "cpu"
SEED = 42
