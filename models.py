"""Neural network models: MLP Encoder, Autoencoder, BiLSTM."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (GNN_HIDDEN_DIM, GNN_OUTPUT_DIM, GNN_DROPOUT,
                    AE_BOTTLENECK, LSTM_HIDDEN,
                    FOCAL_GAMMA, FOCAL_ALPHA, TEMPERATURE)


# ═══════════════════════════════════════════════════════════════════
# Fast MLP Encoder (replaces slow GNN on CPU)
# Takes user rating profile + demographics → enriched embedding
# ═══════════════════════════════════════════════════════════════════

class UserEncoder(nn.Module):
    """Encode user features into learned embeddings using MLP + residual."""
    def __init__(self, in_dim, hidden_dim=GNN_HIDDEN_DIM,
                 out_dim=GNN_OUTPUT_DIM, dropout=GNN_DROPOUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        self.res = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, x):
        h = self.net(x)
        return self.bn(h + self.res(x))


# ═══════════════════════════════════════════════════════════════════
# Autoencoder for dimensionality reduction
# ═══════════════════════════════════════════════════════════════════

class Autoencoder(nn.Module):
    def __init__(self, input_dim, bottleneck=AE_BOTTLENECK):
        super().__init__()
        h1 = max(bottleneck * 2, input_dim // 2)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, bottleneck),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, h1),
            nn.ReLU(),
            nn.Linear(h1, input_dim),
            nn.Sigmoid(),
        )
        self.bottleneck = bottleneck

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded, encoded

    def encode(self, x):
        return self.encoder(x)


# ═══════════════════════════════════════════════════════════════════
# BiLSTM Sequence Model with Focal Loss & Temperature-scaled Softmax
# ═══════════════════════════════════════════════════════════════════

class BiLSTMClusterPredictor(nn.Module):
    def __init__(self, input_dim, hidden_dims=None, num_classes=16):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = LSTM_HIDDEN

        self.lstm_layers = nn.ModuleList()
        prev_dim = input_dim
        for h_dim in hidden_dims:
            self.lstm_layers.append(
                nn.LSTM(prev_dim, h_dim, batch_first=True, bidirectional=True)
            )
            prev_dim = h_dim * 2

        self.classifier = nn.Linear(prev_dim, num_classes)

    def forward(self, x):
        for lstm in self.lstm_layers:
            x, _ = lstm(x)
        out = self.classifier(x[:, -1, :])
        return out


class FocalLoss(nn.Module):
    def __init__(self, gamma=FOCAL_GAMMA, alpha=FOCAL_ALPHA):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        return (focal_weight * ce_loss).mean()


def temperature_softmax(logits, temp=TEMPERATURE):
    return F.softmax(logits / temp, dim=-1)
