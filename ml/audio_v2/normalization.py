import json

import numpy as np

from ml.audio.config import N_MELS

from ml.audio_v2.config import (
    NUM_SAMPLES,
    HOP_LENGTH,
    SPECTROGRAM_FRAMES,
    LFCC_COEFFICIENTS,
)

from ml.audio.normalization import (
    get_feature_configuration as get_log_mel_configuration,
)

from ml.audio_v2.extract_features import (
    get_feature_configuration as get_lfcc_configuration,
)


FEATURE_DIMENSIONS = {
    "log_mel": N_MELS,
    "lfcc": LFCC_COEFFICIENTS,
}

MINIMUM_STD = 1e-6

NORMALIZATION_METHOD = "recording_weighted_per_coefficient"

PADDING_POLICY = "exclude_frame_centers_outside_valid_samples"


def get_representation_configuration(representation):
    if representation == "log_mel":
        return get_log_mel_configuration()

    if representation == "lfcc":
        return get_lfcc_configuration()

    raise ValueError(
        f"Unsupported representation: {representation}"
    )


def get_valid_frame_count(valid_samples):
    valid_samples = int(valid_samples)

    if not 0 < valid_samples <= NUM_SAMPLES:
        raise ValueError(
            "Invalid valid sample count."
        )

    return min(
        SPECTROGRAM_FRAMES,
        (
            valid_samples
            + HOP_LENGTH
            - 1
        ) // HOP_LENGTH,
    )


def create_valid_frame_mask(valid_samples):
    valid_frames = get_valid_frame_count(
        valid_samples
    )

    return (
        np.arange(SPECTROGRAM_FRAMES)
        < valid_frames
    )


class FoldAudioNormalizer:
    def __init__(
        self,
        configuration_path,
        representation,
        fold_name,
        training_manifest_sha256,
    ):
        if representation not in FEATURE_DIMENSIONS:
            raise ValueError(
                "Unsupported acoustic representation."
            )

        with configuration_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            configuration = json.load(file)

        if configuration["fold"] != fold_name:
            raise RuntimeError(
                "Normalization fold mismatch."
            )

        if configuration["representation"] != representation:
            raise RuntimeError(
                "Normalization representation mismatch."
            )

        if configuration["dataset_split"] != "train":
            raise RuntimeError(
                "Normalization must use training data only."
            )

        if configuration["evaluation_partition_used"] is not False:
            raise RuntimeError(
                "Evaluation partition contamination."
            )

        if (
            configuration["training_manifest_sha256"]
            != training_manifest_sha256
        ):
            raise RuntimeError(
                "Normalization manifest fingerprint mismatch."
            )

        if (
            configuration["feature_configuration"]
            != get_representation_configuration(
                representation
            )
        ):
            raise RuntimeError(
                "Feature configuration mismatch."
            )

        if (
            configuration["normalization_method"]
            != NORMALIZATION_METHOD
        ):
            raise RuntimeError(
                "Normalization method mismatch."
            )

        if configuration["padding_policy"] != PADDING_POLICY:
            raise RuntimeError(
                "Padding policy mismatch."
            )

        if configuration["normalized_padding_value"] != 0.0:
            raise RuntimeError(
                "Unexpected normalized padding value."
            )

        self.configuration = configuration

        self.representation = representation

        self.feature_dimension = FEATURE_DIMENSIONS[
            representation
        ]

        self.mean = np.asarray(
            configuration["mean"],
            dtype=np.float32,
        )

        self.standard_deviation = np.asarray(
            configuration["standard_deviation"],
            dtype=np.float32,
        )

        expected_shape = (
            self.feature_dimension,
        )

        if self.mean.shape != expected_shape:
            raise RuntimeError(
                "Invalid normalization mean dimensions."
            )

        if self.standard_deviation.shape != expected_shape:
            raise RuntimeError(
                "Invalid standard deviation dimensions."
            )

        if not np.isfinite(self.mean).all():
            raise RuntimeError(
                "Non-finite normalization mean."
            )

        if not np.isfinite(
            self.standard_deviation
        ).all():
            raise RuntimeError(
                "Non-finite standard deviation."
            )

        if np.any(
            self.standard_deviation < MINIMUM_STD
        ):
            raise RuntimeError(
                "Invalid normalization standard deviation."
            )

    def normalize(
        self,
        features,
        valid_samples,
    ):
        expected_shape = (
            self.feature_dimension,
            SPECTROGRAM_FRAMES,
        )

        if features.shape != expected_shape:
            raise ValueError(
                f"Unexpected feature shape: "
                f"{features.shape}"
            )

        if not np.isfinite(features).all():
            raise ValueError(
                "Non-finite input features."
            )

        features = np.asarray(
            features,
            dtype=np.float32,
        )

        normalized = (
            features - self.mean[:, None]
        ) / self.standard_deviation[:, None]

        mask = create_valid_frame_mask(
            valid_samples
        )

        normalized[:, ~mask] = 0.0

        normalized = np.ascontiguousarray(
            normalized,
            dtype=np.float32,
        )

        if not np.isfinite(normalized).all():
            raise RuntimeError(
                "Non-finite normalized features."
            )

        return normalized, mask