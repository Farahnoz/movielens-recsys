# Movie Recommendation System

**Hybrid Architecture: Autoencoder + Temporal Clustering + BiLSTM → Top-N Recommendations**

A modular, time-aware movie recommendation system built on the MovieLens 100K dataset. The pipeline compresses user rating profiles via a deep autoencoder, clusters users across temporal windows with Hungarian-aligned KMeans, models sequential preference shifts with a Bidirectional LSTM, and generates personalised Top-N recommendations through cluster-level preference aggregation.

## Architecture

```
 Raw Ratings → Item-Mean Imputation → Autoencoder (bottleneck)
    → KMeans Clustering (per time window)
    → Hungarian Temporal Alignment
    → Last-Window Cluster Assignment
    → Group-Aggregated Top-N Recommendations
```

## Components

| Module | Description |
|--------|-------------|
| `data_utils.py` | MovieLens download, 80/20 chronological split, top-300 item trimming, temporal windowing |
| `models.py` | Autoencoder (dimensionality reduction), BiLSTM cluster predictor, Focal Loss |
| `pipeline.py` | KMeans + Hungarian alignment, cluster-based recommendations, evaluation metrics, baselines |
| `main.py` | End-to-end training and evaluation pipeline |
| `config.py` | All hyperparameters in one place |

## Baselines

- **Popularity** — recommend highest-rated items globally
- **User-based CF** — KNN collaborative filtering (k=30)
- **Matrix Factorisation** — SGD-based latent factor model

## Results (MovieLens 100K)

943 users · 300 items · 80/20 chronological split · Top-10

| Model | Precision@10 | Recall@10 | F1@10 | RMSE |
|---|---|---|---|---|
| User-based CF (KNN=30) | 0.0545 | **0.0774** | **0.0640** | — |
| Popularity Baseline | **0.0555** | 0.0643 | 0.0596 | **1.0119** |
| Proposed (AE + Cluster) | 0.0548 | 0.0630 | 0.0586 | 1.0472 |
| Matrix Factorisation | 0.0408 | 0.0452 | 0.0429 | 1.2485 |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (single-threaded to avoid sklearn hangs)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python main.py
```

The dataset is downloaded automatically on first run.

## Configuration

Edit `config.py` to adjust:

- `TOP_ITEMS` — number of most-rated items to keep (default 300)
- `N_WINDOWS` — temporal windows for sequence modeling
- `N_CLUSTERS` — KMeans cluster count
- `AE_BOTTLENECK` — autoencoder bottleneck dimension
- `AE_EPOCHS`, `LSTM_EPOCHS` — training iterations
- `TOP_N` — number of recommendations to generate

## Requirements

- Python 3.9+
- PyTorch ≥ 2.0
- NumPy, Pandas, scikit-learn, SciPy
- tqdm, requests

## License

MIT
