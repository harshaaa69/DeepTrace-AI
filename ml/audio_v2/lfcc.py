import librosa
import numpy as np

from scipy.fft import dct

from ml.audio_v2.config import (
    SAMPLE_RATE,
    NUM_SAMPLES,
    N_FFT,
    WIN_LENGTH,
    HOP_LENGTH,
    SPECTROGRAM_FRAMES,
    LOG_EPSILON,
    LINEAR_FILTERS,
    LFCC_COEFFICIENTS,
    LFCC_F_MIN,
    LFCC_F_MAX,
    LFCC_POWER,
)


def create_linear_filterbank():
    frequencies = np.fft.rfftfreq(
        N_FFT,
        d=1.0 / SAMPLE_RATE,
    )

    boundaries = np.linspace(
        LFCC_F_MIN,
        LFCC_F_MAX,
        LINEAR_FILTERS + 2,
        dtype=np.float64,
    )

    filters = np.zeros(
        (
            LINEAR_FILTERS,
            len(frequencies),
        ),
        dtype=np.float64,
    )

    for index in range(LINEAR_FILTERS):
        left = boundaries[index]

        center = boundaries[index + 1]

        right = boundaries[index + 2]

        rising = (
            frequencies - left
        ) / (center - left)

        falling = (
            right - frequencies
        ) / (right - center)

        filters[index] = np.maximum(
            0.0,
            np.minimum(
                rising,
                falling,
            ),
        )

    if not np.isfinite(filters).all():
        raise RuntimeError(
            "Non-finite linear filter bank."
        )

    if np.any(filters.sum(axis=1) <= 0):
        raise RuntimeError(
            "Empty linear frequency filter."
        )

    filters /= filters.sum(
        axis=1,
        keepdims=True,
    )

    return np.ascontiguousarray(
        filters,
        dtype=np.float32,
    )


class LFCCExtractor:
    def __init__(self):
        self.filterbank = (
            create_linear_filterbank()
        )

    def extract(self, waveform):
        if not isinstance(
            waveform,
            np.ndarray,
        ):
            raise TypeError(
                "Expected a NumPy waveform."
            )

        if waveform.ndim != 1:
            raise ValueError(
                "Expected mono audio."
            )

        if len(waveform) != NUM_SAMPLES:
            raise ValueError(
                "Unexpected audio segment length."
            )

        if not np.isfinite(waveform).all():
            raise ValueError(
                "Non-finite waveform values."
            )

        waveform = np.ascontiguousarray(
            waveform,
            dtype=np.float32,
        )

        spectrum = librosa.stft(
            waveform,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH,
            window="hann",
            center=True,
            pad_mode="constant",
        )

        power_spectrum = np.power(
            np.abs(spectrum),
            LFCC_POWER,
        )

        linear_energy = (
            self.filterbank
            @ power_spectrum
        )

        log_energy = np.log(
            np.maximum(
                linear_energy,
                LOG_EPSILON,
            )
        )

        coefficients = dct(
            log_energy,
            type=2,
            axis=0,
            norm="ortho",
        )

        features = np.ascontiguousarray(
            coefficients[:LFCC_COEFFICIENTS],
            dtype=np.float32,
        )

        expected_shape = (
            LFCC_COEFFICIENTS,
            SPECTROGRAM_FRAMES,
        )

        if features.shape != expected_shape:
            raise RuntimeError(
                "Unexpected LFCC feature shape."
            )

        if not np.isfinite(features).all():
            raise RuntimeError(
                "Non-finite LFCC features."
            )

        return features