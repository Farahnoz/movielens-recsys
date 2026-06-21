"""Data loading with proper train/test split and top-items trimming."""

import os
import zipfile
import requests
import numpy as np
import pandas as pd
from config import (DATA_DIR, DATASET, DATASET_URL, N_WINDOWS, TOP_ITEMS)


def download_movielens():
    dst = os.path.join(DATA_DIR, f"{DATASET}.zip")
    if not os.path.exists(os.path.join(DATA_DIR, DATASET)):
        print(f"Downloading {DATASET}...")
        r = requests.get(DATASET_URL, stream=True)
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        with zipfile.ZipFile(dst, "r") as zf:
            zf.extractall(DATA_DIR)
        os.remove(dst)
    return os.path.join(DATA_DIR, DATASET)


def load_ratings(path):
    cols = ["user_id", "item_id", "rating", "timestamp"]
    df = pd.read_csv(os.path.join(path, "u.data"), sep="\t", names=cols)
    df["user_id"] = df["user_id"] - 1
    df["item_id"] = df["item_id"] - 1
    return df.sort_values("timestamp").reset_index(drop=True)


def trim_top_items(ratings_df, top_n=TOP_ITEMS):
    """Keep only the top-N most-rated items, re-index item IDs 0..top_n-1."""
    item_counts = ratings_df.groupby("item_id").size().sort_values(ascending=False)
    top_items = item_counts.head(top_n).index.tolist()
    df = ratings_df[ratings_df["item_id"].isin(top_items)].copy()
    item_map = {old: new for new, old in enumerate(sorted(top_items))}
    df["item_id"] = df["item_id"].map(item_map)
    return df


def chrono_split(ratings_df, test_frac=0.2):
    train_rows, test_rows = [], []
    for uid, grp in ratings_df.groupby("user_id"):
        grp = grp.sort_values("timestamp")
        n = len(grp)
        n_test = max(1, int(n * test_frac))
        train_rows.append(grp.iloc[:-n_test])
        test_rows.append(grp.iloc[-n_test:])
    train_df = pd.concat(train_rows, ignore_index=True).sort_values("timestamp")
    test_df = pd.concat(test_rows, ignore_index=True)
    return train_df, test_df


def build_windows(ratings_df, n_windows=N_WINDOWS):
    ts = ratings_df["timestamp"].values
    boundaries = np.percentile(ts, np.linspace(0, 100, n_windows + 1))
    boundaries[0] -= 1
    boundaries[-1] += 1
    windows = []
    for w in range(n_windows):
        lo, hi = boundaries[w], boundaries[w + 1]
        mask = (ts > lo) & (ts <= hi)
        windows.append(ratings_df[mask].copy())
    return windows


def build_rating_matrix(df, n_users, n_items):
    R = np.zeros((n_users, n_items), dtype=np.float32)
    for _, row in df.iterrows():
        u, i, r = int(row["user_id"]), int(row["item_id"]), row["rating"]
        if u < n_users and i < n_items:
            R[u, i] = r
    return R


def prepare_data():
    """Load data, trim to top items, chrono split 80/20, build windows."""
    data_path = download_movielens()
    ratings = load_ratings(data_path)

    # Trim to top items
    ratings = trim_top_items(ratings, TOP_ITEMS)
    n_items = ratings["item_id"].max() + 1
    n_users = ratings["user_id"].max() + 1

    # Chronological 80/20 split
    train_df, test_df = chrono_split(ratings, test_frac=0.2)
    print(f"Items: {n_items}, Train ratings: {len(train_df)}, Test: {len(test_df)}")

    # Temporal windows from train
    train_windows = build_windows(train_df)

    # Rating matrices
    train_matrix = build_rating_matrix(train_df, n_users, n_items)
    test_matrix = build_rating_matrix(test_df, n_users, n_items)

    n_test_users = (test_matrix > 0).any(axis=1).sum()
    print(f"Users with test ratings: {n_test_users}/{n_users}")

    return train_df, test_df, train_windows, n_users, n_items, train_matrix, test_matrix
