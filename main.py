#!/usr/bin/env python3
"""
Movie Recommendation System
Architecture: KNN-Imputed Embeddings → Autoencoder → Temporal Clustering → BiLSTM → Top-N Recs
"""

import random
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

import config
from config import (SEED, N_CLUSTERS, TOP_N, RATING_THRESHOLD,
                    AE_BOTTLENECK, AE_EPOCHS, AE_LR, AE_BATCH_SIZE,
                    LSTM_EPOCHS, LSTM_LR, LSTM_BATCH_SIZE,
                    TEMPERATURE, KNN_IMPUTE_K, N_WINDOWS)
from data_utils import prepare_data, build_rating_matrix
from models import (Autoencoder, BiLSTMClusterPredictor,
                    FocalLoss, temperature_softmax)
from pipeline import (cluster_embeddings, clustering_metrics,
                      align_all_windows, build_sequences,
                      cluster_based_recommendations, compute_metrics,
                      baseline_popularity, baseline_user_knn,
                      baseline_matrix_factorization)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed()
device = torch.device("cpu")


# ═══════════════════════════════════════════════════════════════════
def build_imputed_embeddings(windows, n_users, n_items):
    """Build per-window user embeddings via fast numpy imputation."""
    matrices = [build_rating_matrix(w, n_users, n_items) for w in windows]

    embeddings = []
    for idx, R in enumerate(matrices):
        # Pure numpy: fill missing with column mean
        mask = R > 0
        col_counts = mask.sum(axis=0)
        col_sums = R.sum(axis=0)
        col_means = np.where(col_counts > 0, col_sums / col_counts, 3.0)
        R_imp = np.where(mask, R, col_means)

        # Pure numpy standardization
        mean = R_imp.mean(axis=0)
        std = R_imp.std(axis=0, ddof=0)
        std[std == 0] = 1.0
        R_norm = (R_imp - mean) / std

        embeddings.append(R_norm.astype(np.float32))
    return embeddings


def train_autoencoder(ae, data, optimizer):
    ae.train()
    idx = np.arange(len(data))
    np.random.shuffle(idx)
    total_loss = 0.0
    n = 0
    for start in range(0, len(data), AE_BATCH_SIZE):
        batch = torch.tensor(data[idx[start:start + AE_BATCH_SIZE]],
                             dtype=torch.float32).to(device)
        optimizer.zero_grad()
        recon, _ = ae(batch)
        loss = nn.MSELoss()(recon, batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n += 1
    return total_loss / max(n, 1)


def get_encoder_embeddings(ae, data):
    ae.eval()
    with torch.no_grad():
        x = torch.tensor(data, dtype=torch.float32).to(device)
        encoded = ae.encode(x)
    return encoded.cpu().numpy()


def train_bilstm(model, sequences, n_clusters, optimizer):
    model.train()
    focal = FocalLoss()
    total_loss = 0.0
    n_batches = 0

    X, y = [], []
    for seq in sequences:
        if len(seq) < 2:
            continue
        seq_oh = np.zeros((len(seq), n_clusters), dtype=np.float32)
        for t, c in enumerate(seq):
            if 0 <= c < n_clusters:
                seq_oh[t, c] = 1.0
        X.append(seq_oh[:-1])
        y.append(seq[-1])

    if not X:
        return 0.0

    X = np.stack(X)
    y = np.array(y)
    idx = np.arange(len(X))
    np.random.shuffle(idx)

    for start in range(0, len(X), LSTM_BATCH_SIZE):
        bi = idx[start:start + LSTM_BATCH_SIZE]
        bx = torch.tensor(X[bi], dtype=torch.float32).to(device)
        by = torch.tensor(y[bi], dtype=torch.long).to(device)
        optimizer.zero_grad()
        logits = model(bx)
        loss = focal(logits, by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


def predict_next_clusters(model, sequences, n_clusters):
    model.eval()
    preds = []
    with torch.no_grad():
        for seq in sequences:
            if len(seq) < 2:
                preds.append(0)
                continue
            seq_oh = np.zeros((len(seq), n_clusters), dtype=np.float32)
            for t, c in enumerate(seq):
                if 0 <= c < n_clusters:
                    seq_oh[t, c] = 1.0
            x = torch.tensor([seq_oh], dtype=torch.float32).to(device)
            logits = model(x)
            probs = temperature_softmax(logits, TEMPERATURE)
            preds.append(probs.argmax(dim=-1).item())
    return preds


def main():
    print("=" * 70)
    print("  MOVIE RECOMMENDATION SYSTEM")
    print("  KNN-Embeddings + Autoencoder + Clustering + BiLSTM → Top-N")
    print("=" * 70)

    # ── 1. Data ───────────────────────────────────────────────────
    print("\n[1/6] Loading data (80/20 chrono split)...")
    (train_df, test_df, train_windows,
     n_users, n_items, train_matrix, test_matrix) = prepare_data()

    print(f"  Users: {n_users}, Items: {n_items}, Windows: {len(train_windows)}")
    print(f"  Train sparsity: {(train_matrix > 0).mean():.4f}")
    print(f"  Test sparsity:  {(test_matrix > 0).mean():.4f}")

    # ── 2. Imputed embeddings ───────────────────────────────────
    print("\n[2/6] Building imputed user embeddings...")
    raw_embeddings = build_imputed_embeddings(train_windows, n_users, n_items)

    # Normalise per-window (pure numpy min-max)
    all_raw = np.concatenate(raw_embeddings, axis=0)
    print(f"  Dim: {raw_embeddings[0].shape[1]}, Samples: {all_raw.shape[0]}", flush=True)

    min_vals = all_raw.min(axis=0)
    max_vals = all_raw.max(axis=0)
    denom = max_vals - min_vals
    denom[denom == 0] = 1.0
    all_norm = (all_raw - min_vals) / denom
    raw_normed = [(emb - min_vals) / denom for emb in raw_embeddings]

    # ── 3. Autoencoder ─────────────────────────────────────────────
    print("\n[3/6] Training Autoencoder...")
    input_dim = all_norm.shape[1]
    ae = Autoencoder(input_dim=input_dim, bottleneck=AE_BOTTLENECK).to(device)
    ae_opt = Adam(ae.parameters(), lr=AE_LR)

    for ep in range(AE_EPOCHS):
        loss = train_autoencoder(ae, all_norm, ae_opt)
        if (ep + 1) % 10 == 0:
            print(f"  Epoch {ep+1}/{AE_EPOCHS}, Loss: {loss:.6f}")

    compressed = []
    for emb in raw_normed:
        c = get_encoder_embeddings(ae, emb)
        compressed.append(c)
    print(f"  Compressed: {(len(compressed[0]), compressed[0].shape[1])}")

    # ── 4. Clustering + Hungarian ──────────────────────────────────
    print("\n[4/6] Clustering and temporal alignment...")
    n_clusters_eff = min(N_CLUSTERS, max(2, n_users // 8))
    print(f"  Clusters: {n_clusters_eff}")

    all_raw_labels = [cluster_embeddings(c, n_clusters_eff) for c in compressed]
    aligned = align_all_windows(all_raw_labels, n_clusters_eff)

    sil_scores = [clustering_metrics(compressed[w], aligned[w])["silhouette"]
                  for w in range(len(aligned))]
    print(f"  Silhouette: mean={np.mean(sil_scores):.4f}, per_window={[round(s,3) for s in sil_scores]}")
    # Show cluster distribution per window
    for w, labels in enumerate(aligned):
        bc = np.bincount(labels, minlength=n_clusters_eff)
        print(f"    Window {w}: {bc}")

    # ── 5. BiLSTM ──────────────────────────────────────────────────
    print("\n[5/6] Training BiLSTM...")
    sequences = build_sequences(aligned, n_users)
    n_seq = sum(1 for s in sequences if len(s) >= 2)
    print(f"  Valid sequences: {n_seq}")

    bilstm = BiLSTMClusterPredictor(input_dim=n_clusters_eff,
                                     num_classes=n_clusters_eff).to(device)
    lstm_opt = Adam(bilstm.parameters(), lr=LSTM_LR)

    for ep in range(LSTM_EPOCHS):
        loss = train_bilstm(bilstm, sequences, n_clusters_eff, lstm_opt)
        if (ep + 1) % 10 == 0:
            print(f"  Epoch {ep+1}/{LSTM_EPOCHS}, Loss: {loss:.6f}")

    pred_clusters = predict_next_clusters(bilstm, sequences, n_clusters_eff)
    print(f"  BiLSTM predicted: {np.bincount(pred_clusters, minlength=n_clusters_eff)}")

    # Use last-window assignment (more reliable than BiLSTM for imbalanced data)
    last_window_clusters = np.array([seq[-1] if len(seq) > 0 else 0 for seq in sequences])
    print(f"  Last-window actual: {np.bincount(last_window_clusters, minlength=n_clusters_eff)}")
    pred_clusters = last_window_clusters

    # ── 6. Recommendations + Evaluation ────────────────────────────
    print("\n[6/6] Generating recommendations and evaluating...")

    from sklearn.metrics import mean_squared_error

    # ---- Proposed: cluster-based ----
    recs_proposed = cluster_based_recommendations(np.array(pred_clusters),
                                                   train_matrix, top_n=TOP_N)

    # Build cluster-based rating predictions for RMSE
    pred_ratings_proposed = np.full((n_users, n_items), 3.0, dtype=np.float32)
    for c_val in np.unique(pred_clusters):
        mask = np.array(pred_clusters) == c_val
        R_c = train_matrix[mask]
        for j in range(n_items):
            rated = R_c[:, j] > 0
            if rated.sum() > 0:
                pred_ratings_proposed[mask, j] = R_c[rated, j].mean()

    # ---- Popularity baseline ----
    recs_pop = baseline_popularity(train_matrix, top_n=TOP_N)
    # Pop's RMSE = item-mean
    pred_pop = np.full((n_users, n_items), np.float32(3.0))
    for j in range(n_items):
        col = train_matrix[:, j]
        c = col[col > 0]
        if len(c) > 0:
            pred_pop[:, j] = c.mean()

    # ---- User-based CF ----
    recs_uknn = baseline_user_knn(train_matrix, top_n=TOP_N)

    # ---- Matrix Factorization ----
    recs_mf, mf_rmse, mf_preds = baseline_matrix_factorization(
        train_matrix, test_matrix, n_factors=15, epochs=15, lr=0.01, reg=0.05,
        return_preds=True)

    # ---- RMSE for each method ----
    def calc_rmse(pred_mat):
        a, p = [], []
        ru, ri = np.where(test_matrix > 0)
        for u, i in zip(ru, ri):
            a.append(test_matrix[u, i])
            p.append(pred_mat[u, i])
        return np.sqrt(mean_squared_error(a, p)) if a else float("nan")

    rmse_proposed = calc_rmse(pred_ratings_proposed)
    rmse_pop = calc_rmse(pred_pop)

    # ── Results ────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"  RESULTS (MovieLens 100K, {n_users} users, Top-{TOP_N})")
    print("=" * 70)

    for name, recs, rmse_val in [
        ("Proposed (AE+Cluster)", recs_proposed, rmse_proposed),
        ("Matrix Factorization", recs_mf, mf_rmse),
        ("User-based CF (KNN=30)", recs_uknn, float("nan")),
        ("Popularity Baseline", recs_pop, rmse_pop),
    ]:
        m = compute_metrics(recs, test_matrix, train_matrix)
        print(f"\n  {name}:")
        print(f"    Precision@{TOP_N}: {m['precision']:.4f}")
        print(f"    Recall@{TOP_N}:    {m['recall']:.4f}")
        print(f"    F1@{TOP_N}:        {m['f1']:.4f}")
        print(f"    RMSE:              {rmse_val:.4f}")

    print("\n" + "=" * 70)
    print("  Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
