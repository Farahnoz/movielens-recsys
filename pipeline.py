"""Clustering, temporal alignment, recommendation, and evaluation."""

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score,
                             davies_bouldin_score,
                             calinski_harabasz_score)
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

from config import N_CLUSTERS, TOP_N, RATING_THRESHOLD


def cluster_embeddings(embeddings, n_clusters, seed=42):
    """Cluster user embeddings using KMeans with L2 normalization."""
    from sklearn.preprocessing import normalize
    n = len(embeddings)
    k = min(n_clusters, max(2, n // 4))
    # L2-normalize for better cluster balance
    emb_norm = normalize(embeddings, norm="l2")
    kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(emb_norm)
    return labels


def clustering_metrics(embeddings, labels):
    """Compute Silhouette, Davies-Bouldin, Calinski-Harabasz scores."""
    unique = np.unique(labels)
    if len(unique) < 2 or len(embeddings) <= len(unique):
        return {"silhouette": 0, "davies_bouldin": 0, "calinski_harabasz": 0}
    try:
        return {
            "silhouette": silhouette_score(embeddings, labels),
            "davies_bouldin": davies_bouldin_score(embeddings, labels),
            "calinski_harabasz": calinski_harabasz_score(embeddings, labels),
        }
    except Exception:
        return {"silhouette": 0, "davies_bouldin": 0, "calinski_harabasz": 0}


def hungarian_align(clusters_a, clusters_b, n_clusters):
    """Align cluster labels in window B to match A via Hungarian algorithm."""
    cost = np.zeros((n_clusters, n_clusters), dtype=np.float32)
    for i in range(n_clusters):
        mask_i = clusters_a == i
        for j in range(n_clusters):
            mask_j = clusters_b == j
            overlap = (mask_i & mask_j).sum()
            cost[i, j] = -overlap

    row_ind, col_ind = linear_sum_assignment(cost)
    mapping = {old: new for new, old in zip(col_ind, row_ind)}
    aligned = np.array([mapping.get(c, c) for c in clusters_b])
    return aligned


def align_all_windows(all_clusters, n_clusters):
    """Align cluster identities across all time windows."""
    aligned = [all_clusters[0]]
    for w in range(1, len(all_clusters)):
        al = hungarian_align(aligned[w - 1], all_clusters[w], n_clusters)
        aligned.append(al)
    return aligned


def build_sequences(aligned_clusters, n_users):
    """Build sequences of cluster assignments for each user."""
    seqs = []
    for u in range(n_users):
        seq = np.array([aligned_clusters[w][u] for w in range(len(aligned_clusters))])
        seqs.append(seq)
    return seqs


def cluster_based_recommendations(cluster_labels, train_matrix, top_n=TOP_N):
    """Generate Top-N item recommendations based on cluster preference aggregation."""
    n_users, n_items = train_matrix.shape
    unique_clusters = np.unique(cluster_labels)
    n_clusters_actual = len(unique_clusters)

    # Compute per-cluster average ratings
    cluster_avg = np.zeros((n_clusters_actual, n_items), dtype=np.float32)
    cluster_sizes = np.zeros(n_clusters_actual, dtype=np.int32)
    for idx, c_val in enumerate(unique_clusters):
        mask = cluster_labels == c_val
        cluster_sizes[idx] = mask.sum()
        R_c = train_matrix[mask]
        rated_mask = R_c > 0
        for j in range(n_items):
            col_rated = rated_mask[:, j]
            if col_rated.sum() > 0:
                cluster_avg[idx, j] = R_c[col_rated, j].mean()

    # Map cluster label to idx
    c_to_idx = {c_val: idx for idx, c_val in enumerate(unique_clusters)}

    recs = {}
    for u in range(n_users):
        c = cluster_labels[u]
        avg_r = cluster_avg[c_to_idx[c]].copy()
        avg_r[train_matrix[u] > 0] = -999  # exclude seen
        top_items = np.argsort(avg_r)[-top_n:][::-1]
        recs[u] = list(top_items[:top_n])

    return recs


def compute_metrics(recommendations, test_matrix, train_matrix,
                    rating_threshold=RATING_THRESHOLD, k=TOP_N):
    """Compute Precision@K, Recall@K, F1@K, and RMSE.

    Args:
        recommendations: dict {user_id: [item_ids]}
        test_matrix: [n_users, n_items] with ground truth test ratings
        train_matrix: [n_users, n_items] with train ratings (for excluding seen)
        rating_threshold: rating >= threshold → relevant
        k: top-K cutoff
    """
    n_users = test_matrix.shape[0]

    precisions = []
    recalls = []
    rmse_vals = []

    for u in range(n_users):
        relevant = set(np.where(test_matrix[u] >= rating_threshold)[0])

        if not relevant:
            continue

        rec_list = recommendations.get(u, [])
        if not rec_list:
            precisions.append(0.0)
            recalls.append(0.0)
            continue

        hit = sum(1 for i in rec_list[:k] if i in relevant)
        precisions.append(hit / k if k > 0 else 0.0)
        recalls.append(hit / len(relevant) if len(relevant) > 0 else 0.0)

        # RMSE: cluster-level predicted rating vs actual
        rated_in_test = np.where(test_matrix[u] > 0)[0]
        if len(rated_in_test) > 0:
            # For RMSE, use average train rating per cluster as prediction
            for i in rated_in_test:
                actual = test_matrix[u, i]
                # Simple baseline: use overall item average from train
                train_rated = train_matrix[:, i] > 0
                if train_rated.sum() > 0:
                    pred = train_matrix[train_rated, i].mean()
                else:
                    pred = train_matrix[train_matrix > 0].mean()
                rmse_vals.append((pred - actual) ** 2)

    precision = np.mean(precisions) if precisions else 0.0
    recall = np.mean(recalls) if recalls else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    rmse = np.sqrt(np.mean(rmse_vals)) if rmse_vals else 0.0

    return {"precision": precision, "recall": recall, "f1": f1, "rmse": rmse}


def baseline_popularity(train_matrix, top_n=TOP_N):
    """Popularity baseline: recommend items with highest average rating globally."""
    n_users, n_items = train_matrix.shape
    avg_ratings = np.zeros(n_items)
    for j in range(n_items):
        rated = train_matrix[:, j] > 0
        if rated.sum() > 0:
            avg_ratings[j] = train_matrix[rated, j].mean()

    recs = {}
    for u in range(n_users):
        scores = avg_ratings.copy()
        scores[train_matrix[u] > 0] = -999
        recs[u] = list(np.argsort(scores)[-top_n:][::-1])
    return recs


def baseline_user_knn(train_matrix, top_n=TOP_N, k=30):
    """User-based CF: predict ratings from KNN neighbors."""
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.impute import KNNImputer

    n_users, n_items = train_matrix.shape

    # Impute for similarity computation
    if n_users >= 6:
        imp = KNNImputer(n_neighbors=5, weights="distance")
        R_dense = imp.fit_transform(train_matrix)
    else:
        R_dense = train_matrix.copy()

    sim = cosine_similarity(R_dense)
    np.fill_diagonal(sim, 0)

    recs = {}
    for u in range(n_users):
        neighbors = np.argsort(sim[u])[-k:][::-1]
        neighbor_r = train_matrix[neighbors]
        avg_scores = np.zeros(n_items)
        for j in range(n_items):
            rated = neighbor_r[:, j] > 0
            if rated.sum() > 0:
                avg_scores[j] = neighbor_r[rated, j].mean()
        avg_scores[train_matrix[u] > 0] = -999
        recs[u] = list(np.argsort(avg_scores)[-top_n:][::-1])
    return recs


def baseline_matrix_factorization(train_matrix, test_matrix, n_factors=20,
                                  epochs=30, lr=0.01, reg=0.1,
                                  return_preds=False):
    """Simple Matrix Factorization (SGD) as a strong baseline."""
    import torch
    import torch.nn as nn
    n_users, n_items = train_matrix.shape

    device = torch.device("cpu")
    U = nn.Parameter(torch.randn(n_users, n_factors, device=device) * 0.01)
    V = nn.Parameter(torch.randn(n_items, n_factors, device=device) * 0.01)
    biases_u = nn.Parameter(torch.zeros(n_users, device=device))
    biases_i = nn.Parameter(torch.zeros(n_items, device=device))
    global_bias = train_matrix[train_matrix > 0].mean()

    rows, cols = np.where(train_matrix > 0)
    train_indices = list(zip(rows, cols))

    optimizer = torch.optim.Adam([U, V, biases_u, biases_i], lr=lr)

    for epoch in range(epochs):
        np.random.shuffle(train_indices)
        total_loss = 0.0
        for u, i in train_indices:
            pred = (U[u] * V[i]).sum() + biases_u[u] + biases_i[i] + global_bias
            target = torch.tensor(train_matrix[u, i], dtype=torch.float32, device=device)
            loss = (pred - target) ** 2 + reg * (U[u].pow(2).sum() + V[i].pow(2).sum())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 10 == 0:
            print(f"  MF epoch {epoch+1}/{epochs}, loss: {total_loss/len(train_indices):.4f}")

    # Predictions
    U_np = U.detach().numpy()
    V_np = V.detach().numpy()
    bu = biases_u.detach().numpy()
    bi = biases_i.detach().numpy()
    pred_matrix = U_np @ V_np.T + bu[:, None] + bi[None, :] + global_bias

    # Compute RMSE
    actual = []
    preds = []
    ru, ri = np.where(test_matrix > 0)
    for u, i in zip(ru, ri):
        actual.append(test_matrix[u, i])
        preds.append(pred_matrix[u, i])
    from sklearn.metrics import mean_squared_error
    mf_rmse = np.sqrt(mean_squared_error(actual, preds)) if actual else float("nan")

    # Generate Top-N recs
    recs = {}
    for u in range(n_users):
        scores = pred_matrix[u].copy()
        scores[train_matrix[u] > 0] = -999
        top_items = np.argsort(scores)[-TOP_N:][::-1]
        recs[u] = list(top_items)

    if return_preds:
        return recs, mf_rmse, pred_matrix
    return recs, mf_rmse
