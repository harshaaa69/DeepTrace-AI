import torch

from torch import nn

from ml.video.config import (
    FEATURE_DIM,
    HIDDEN_SIZE,
    NUM_LSTM_LAYERS,
    DROPOUT,
    SEQUENCE_LENGTH,
)


class DeepfakeVideoModel(nn.Module):
    def __init__(
        self,
        feature_dim=FEATURE_DIM,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LSTM_LAYERS,
        dropout=DROPOUT,
    ):
        super().__init__()

        self.feature_dim = feature_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.normalization = nn.LayerNorm(
            feature_dim
        )

        self.temporal_encoder = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=(
                dropout
                if num_layers > 1
                else 0.0
            ),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, 1),
        )

    def extract_temporal_features(self, features):
        if features.ndim != 3:
            raise ValueError(
                "Expected a three-dimensional feature tensor."
            )

        if features.shape[1] != SEQUENCE_LENGTH:
            raise ValueError(
                "Invalid temporal sequence length."
            )

        if features.shape[2] != self.feature_dim:
            raise ValueError(
                "Invalid spatial feature dimension."
            )

        normalized_features = self.normalization(
            features
        )

        _, (hidden_state, _) = self.temporal_encoder(
            normalized_features
        )

        forward_hidden = hidden_state[-2]
        backward_hidden = hidden_state[-1]

        temporal_features = torch.cat(
            (
                forward_hidden,
                backward_hidden,
            ),
            dim=1,
        )

        return temporal_features

    def forward(self, features):
        temporal_features = (
            self.extract_temporal_features(
                features
            )
        )

        logits = self.classifier(
            temporal_features
        )

        return logits.squeeze(1)

    def predict_proba(self, features):
        return torch.sigmoid(
            self.forward(features)
        )


def create_model():
    return DeepfakeVideoModel()