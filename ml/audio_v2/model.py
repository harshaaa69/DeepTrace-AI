import torch

from torch import nn

from ml.audio_v2.normalization import (
    FEATURE_DIMENSIONS,
)


ARCHITECTURE = "Masked Residual CNN"

INPUT_CHANNELS = 1

STAGE_CHANNELS = (16, 32, 64, 128)

CLASSIFIER_HIDDEN_SIZE = 128

DROPOUT = 0.3

POOLING_EPSILON = 1e-6

EMBEDDING_DIMENSION = STAGE_CHANNELS[-1] * 2


def apply_mask(features, mask):
    return features.masked_fill(
        ~mask[:, None, None, :],
        0.0,
    )


def downsample_mask(mask, stride):
    if stride == 1:
        return mask

    return mask[:, ::stride]


class SpatialChannelNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.normalization = nn.LayerNorm(
            channels
        )

    def forward(self, features):
        features = features.permute(
            0,
            2,
            3,
            1,
        )

        features = self.normalization(
            features
        )

        return features.permute(
            0,
            3,
            1,
            2,
        ).contiguous()


class MaskedConvStem(nn.Module):
    def __init__(
        self,
        input_channels,
        output_channels,
    ):
        super().__init__()

        self.stride = 2

        self.convolution = nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            bias=False,
        )

        self.normalization = (
            SpatialChannelNorm(
                output_channels
            )
        )

        self.activation = nn.ReLU()

    def forward(self, features, mask):
        features = apply_mask(
            features,
            mask,
        )

        features = self.convolution(
            features
        )

        mask = downsample_mask(
            mask,
            self.stride,
        )

        features = self.normalization(
            features
        )

        features = self.activation(
            features
        )

        features = apply_mask(
            features,
            mask,
        )

        return features, mask


class MaskedResidualBlock(nn.Module):
    def __init__(
        self,
        input_channels,
        output_channels,
        stride=1,
    ):
        super().__init__()

        if stride not in (1, 2):
            raise ValueError(
                "Residual stride must be 1 or 2."
            )

        self.stride = stride

        self.convolution1 = nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )

        self.normalization1 = (
            SpatialChannelNorm(
                output_channels
            )
        )

        self.convolution2 = nn.Conv2d(
            output_channels,
            output_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        self.normalization2 = (
            SpatialChannelNorm(
                output_channels
            )
        )

        self.activation = nn.ReLU()

        if (
            input_channels != output_channels
            or stride != 1
        ):
            self.projection = nn.Sequential(
                nn.Conv2d(
                    input_channels,
                    output_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                SpatialChannelNorm(
                    output_channels
                ),
            )

        else:
            self.projection = nn.Identity()

    def forward(self, features, mask):
        features = apply_mask(
            features,
            mask,
        )

        output_mask = downsample_mask(
            mask,
            self.stride,
        )

        residual = self.projection(
            features
        )

        residual = apply_mask(
            residual,
            output_mask,
        )

        output = self.convolution1(
            features
        )

        output = self.normalization1(
            output
        )

        output = self.activation(
            output
        )

        output = apply_mask(
            output,
            output_mask,
        )

        output = self.convolution2(
            output
        )

        output = self.normalization2(
            output
        )

        output = apply_mask(
            output,
            output_mask,
        )

        output = self.activation(
            output + residual
        )

        output = apply_mask(
            output,
            output_mask,
        )

        return output, output_mask


class MaskedStatisticalPooling(nn.Module):
    def __init__(
        self,
        epsilon=POOLING_EPSILON,
    ):
        super().__init__()

        self.epsilon = epsilon

    def forward(self, features, mask):
        features = apply_mask(
            features,
            mask,
        )

        spatial_mask = (
            mask[:, None, None, :]
            .to(features.dtype)
        )

        frequency_bins = features.shape[2]

        denominator = (
            spatial_mask.sum(
                dim=(2, 3)
            )
            * frequency_bins
        ).clamp_min(1.0)

        mean = (
            features.sum(
                dim=(2, 3)
            )
            / denominator
        )

        centered = (
            features
            - mean[:, :, None, None]
        )

        squared = (
            centered.square()
            * spatial_mask
        )

        variance = (
            squared.sum(
                dim=(2, 3)
            )
            / denominator
        )

        standard_deviation = torch.sqrt(
            variance.clamp_min(0.0)
            + self.epsilon
        )

        return torch.cat(
            (
                mean,
                standard_deviation,
            ),
            dim=1,
        )


class DeepfakeAudioV2Model(nn.Module):
    def __init__(
        self,
        representation="lfcc",
    ):
        super().__init__()

        if representation not in FEATURE_DIMENSIONS:
            raise ValueError(
                "Unsupported acoustic representation."
            )

        self.representation = representation

        self.feature_dimension = (
            FEATURE_DIMENSIONS[representation]
        )

        self.embedding_dimension = (
            EMBEDDING_DIMENSION
        )

        self.stem = MaskedConvStem(
            INPUT_CHANNELS,
            STAGE_CHANNELS[0],
        )

        self.stages = nn.ModuleList(
            [
                MaskedResidualBlock(
                    16,
                    16,
                    stride=1,
                ),
                MaskedResidualBlock(
                    16,
                    32,
                    stride=2,
                ),
                MaskedResidualBlock(
                    32,
                    64,
                    stride=2,
                ),
                MaskedResidualBlock(
                    64,
                    128,
                    stride=2,
                ),
            ]
        )

        self.pooling = (
            MaskedStatisticalPooling()
        )

        self.classifier = nn.Sequential(
            nn.Linear(
                EMBEDDING_DIMENSION,
                CLASSIFIER_HIDDEN_SIZE,
            ),
            nn.LayerNorm(
                CLASSIFIER_HIDDEN_SIZE
            ),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(
                CLASSIFIER_HIDDEN_SIZE,
                1,
            ),
        )

    def validate_inputs(self, features, mask):
        if features.ndim != 4:
            raise ValueError(
                "Expected four-dimensional audio features."
            )

        if features.shape[0] == 0:
            raise ValueError(
                "Empty feature batch."
            )

        if features.shape[1] != INPUT_CHANNELS:
            raise ValueError(
                "Unexpected input channel count."
            )

        if features.shape[2] != self.feature_dimension:
            raise ValueError(
                "Incorrect acoustic feature dimension."
            )

        if features.shape[3] == 0:
            raise ValueError(
                "Empty time dimension."
            )

        if mask.ndim != 2:
            raise ValueError(
                "Expected a two-dimensional frame mask."
            )

        if mask.shape != (
            features.shape[0],
            features.shape[3],
        ):
            raise ValueError(
                "Frame mask shape mismatch."
            )

        if mask.dtype != torch.bool:
            raise ValueError(
                "Frame mask must use Boolean values."
            )

        if features.dtype != torch.float32:
            raise ValueError(
                "Expected Float32 input features."
            )

        if features.device != mask.device:
            raise ValueError(
                "Features and mask must share a device."
            )

        if not torch.all(
            mask.any(dim=1)
        ).item():
            raise ValueError(
                "Every recording requires valid frames."
            )

        if not torch.all(
            mask[:, 0]
        ).item():
            raise ValueError(
                "Valid frames must begin at index zero."
            )

        if torch.any(
            mask[:, 1:] & ~mask[:, :-1]
        ).item():
            raise ValueError(
                "Expected contiguous valid-frame masks."
            )

    def encode(self, features, mask):
        self.validate_inputs(
            features,
            mask,
        )

        features, mask = self.stem(
            features,
            mask,
        )

        for stage in self.stages:
            features, mask = stage(
                features,
                mask,
            )

        return features, mask

    def extract_features(self, features, mask):
        encoded, encoded_mask = self.encode(
            features,
            mask,
        )

        return self.pooling(
            encoded,
            encoded_mask,
        )

    def forward(self, features, mask):
        embedding = self.extract_features(
            features,
            mask,
        )

        logits = self.classifier(
            embedding
        )

        return logits.squeeze(1)

    def predict_proba(self, features, mask):
        return torch.sigmoid(
            self.forward(
                features,
                mask,
            )
        )


def create_model(representation="lfcc"):
    return DeepfakeAudioV2Model(
        representation=representation
    )


def get_model_configuration(representation):
    if representation not in FEATURE_DIMENSIONS:
        raise ValueError(
            "Unsupported acoustic representation."
        )

    return {
        "architecture": ARCHITECTURE,
        "representation": representation,
        "input_channels": INPUT_CHANNELS,
        "feature_dimension": (
            FEATURE_DIMENSIONS[representation]
        ),
        "stage_channels": list(STAGE_CHANNELS),
        "stage_strides": [1, 2, 2, 2],
        "stem_stride": 2,
        "normalization": "spatial_channel_layer_norm",
        "pooling": "masked_mean_standard_deviation",
        "pooling_epsilon": POOLING_EPSILON,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "classifier_hidden_size": CLASSIFIER_HIDDEN_SIZE,
        "dropout": DROPOUT,
        "output_logits": 1,
    }