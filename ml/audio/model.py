import torch

from torch import nn

from ml.audio.config import (
    INPUT_CHANNELS,
    CONV_CHANNELS,
    POOL_OUTPUT_SIZE,
    CLASSIFIER_HIDDEN_SIZE,
    DROPOUT,
    N_MELS,
    SPECTROGRAM_FRAMES,
)


class AudioConvBlock(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels=input_channels,
                out_channels=output_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(
                output_channels
            ),
            nn.ReLU(
                inplace=True
            ),
            nn.MaxPool2d(
                kernel_size=2,
                stride=2,
            ),
        )

    def forward(self, features):
        return self.block(features)


class DeepfakeAudioModel(nn.Module):
    def __init__(
        self,
        input_channels=INPUT_CHANNELS,
        conv_channels=CONV_CHANNELS,
        pool_output_size=POOL_OUTPUT_SIZE,
        hidden_size=CLASSIFIER_HIDDEN_SIZE,
        dropout=DROPOUT,
    ):
        super().__init__()

        blocks = []

        current_channels = input_channels

        for output_channels in conv_channels:
            blocks.append(
                AudioConvBlock(
                    current_channels,
                    output_channels,
                )
            )

            current_channels = output_channels

        self.encoder = nn.Sequential(
            *blocks
        )

        self.pooling = nn.AdaptiveAvgPool2d(
            pool_output_size
        )

        feature_dim = (
            conv_channels[-1]
            * pool_output_size[0]
            * pool_output_size[1]
        )

        self.feature_dim = feature_dim

        self.classifier = nn.Sequential(
            nn.Linear(
                feature_dim,
                hidden_size,
            ),
            nn.ReLU(
                inplace=True
            ),
            nn.Dropout(
                p=dropout
            ),
            nn.Linear(
                hidden_size,
                1,
            ),
        )

    def extract_features(self, features):
        if features.ndim != 4:
            raise ValueError(
                "Expected a four-dimensional CNN input."
            )

        if tuple(features.shape[1:]) != (
            INPUT_CHANNELS,
            N_MELS,
            SPECTROGRAM_FRAMES,
        ):
            raise ValueError(
                f"Unexpected audio input shape: {features.shape}"
            )

        encoded = self.encoder(
            features
        )

        pooled = self.pooling(
            encoded
        )

        return torch.flatten(
            pooled,
            start_dim=1,
        )

    def forward(self, features):
        encoded = self.extract_features(
            features
        )

        logits = self.classifier(
            encoded
        )

        return logits.squeeze(1)

    def predict_proba(self, features):
        return torch.sigmoid(
            self.forward(features)
        )


def create_model():
    return DeepfakeAudioModel()