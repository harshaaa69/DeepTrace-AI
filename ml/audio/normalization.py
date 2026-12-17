import json
from pathlib import Path

import numpy as np

from ml.audio.config import (
    REPORT_DIR,
    NUM_SAMPLES,
    SAMPLE_RATE,
    HOP_LENGTH,
    N_MELS,
    N_FFT,
    WIN_LENGTH,
    SPECTROGRAM_FRAMES,
    STRIDE_SAMPLES,
    F_MIN,
    F_MAX,
    MEL_POWER,
    LOG_EPSILON,
)


NORMALIZATION_PATH = (
    REPORT_DIR / "normalization_config.json"
)


def get_feature_configuration():
    return {
        "sample_rate": SAMPLE_RATE,
        "segment_samples": NUM_SAMPLES,
        "stride_samples": STRIDE_SAMPLES,
        "n_mels": N_MELS,
        "n_fft": N_FFT,
        "win_length": WIN_LENGTH,
        "hop_length": HOP_LENGTH,
        "spectrogram_frames": SPECTROGRAM_FRAMES,
        "f_min": F_MIN,
        "f_max": F_MAX,
        "mel_power": MEL_POWER,
        "log_epsilon": LOG_EPSILON,
        "window": "hann",
        "center": True,
        "pad_mode": "constant",
        "mel_scale": "slaney",
        "mel_normalization": "slaney",
        "logarithm": "natural",
    }


def get_valid_frame_count(valid_samples):
    if not isinstance(
        valid_samples,
        (int, np.integer),
    ):
        raise TypeError(
            "Valid sample count must be an integer."
        )

    if not 0 < valid_samples <= NUM_SAMPLES:
        raise ValueError(
            "Invalid number of valid audio samples."
        )

    count = (
        valid_samples + HOP_LENGTH - 1
    ) // HOP_LENGTH

    return min(
        int(count),
        SPECTROGRAM_FRAMES,
    )


def create_valid_frame_mask(valid_samples):
    valid_frames = get_valid_frame_count(
        valid_samples
    )

    mask = (
        np.arange(SPECTROGRAM_FRAMES)
        < valid_frames
    )

    return mask


class AudioNormalizer:
    def __init__(
        self,
        configuration_path=NORMALIZATION_PATH,
    ):
        configuration_path = Path(
            configuration_path
        )

        if not configuration_path.is_file():
            raise FileNotFoundError(
                "Audio normalization configuration not found."
            )

        with configuration_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            configuration = json.load(file)

        if configuration["dataset_split"] != "train":
            raise RuntimeError(
                "Normalization must use training data only."
            )

        if (
            configuration["feature_configuration"]
            != get_feature_configuration()
        ):
            raise RuntimeError(
                "Normalization feature configuration mismatch."
            )

        self.mean = np.asarray(
            configuration["mean"],
            dtype=np.float32,
        )

        self.std = np.asarray(
            configuration["standard_deviation"],
            dtype=np.float32,
        )

        if self.mean.shape != (N_MELS,):
            raise ValueError(
                "Invalid normalization mean dimensions."
            )

        if self.std.shape != (N_MELS,):
            raise ValueError(
                "Invalid normalization standard deviation dimensions."
            )

        if not np.isfinite(self.mean).all():
            raise ValueError(
                "Non-finite normalization means."
            )

        if not np.isfinite(self.std).all():
            raise ValueError(
                "Non-finite normalization standard deviations."
            )

        if np.any(self.std <= 0):
            raise ValueError(
                "Normalization standard deviations must be positive."
            )

        self.configuration = configuration

    def normalize(
        self,
        spectrogram,
        valid_samples,
    ):
        if not isinstance(
            spectrogram,
            np.ndarray,
        ):
            raise TypeError(
                "Expected a NumPy spectrogram."
            )

        if spectrogram.shape != (
            N_MELS,
            SPECTROGRAM_FRAMES,
        ):
            raise ValueError(
                "Invalid spectrogram dimensions."
            )

        if not np.isfinite(spectrogram).all():
            raise ValueError(
                "Non-finite spectrogram values."
            )

        mask = create_valid_frame_mask(
            valid_samples
        )

        feature = np.asarray(
            spectrogram,
            dtype=np.float32,
        )

        normalized = (
            feature - self.mean[:, None]
        ) / self.std[:, None]

        normalized[:, ~mask] = 0.0

        normalized = np.ascontiguousarray(
            normalized,
            dtype=np.float32,
        )

        if not np.isfinite(normalized).all():
            raise RuntimeError(
                "Non-finite normalized spectrogram."
            )

        return normalized