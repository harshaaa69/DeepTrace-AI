import numpy as np

from ml.audio_v2.config import (
    SAMPLE_RATE,
    NUM_SAMPLES,
)


AUGMENTATION_PROBABILITY = 0.5

GAIN_PROBABILITY = 0.5

NOISE_PROBABILITY = 0.4

SHIFT_PROBABILITY = 0.4

SILENCE_PROBABILITY = 0.3

GAIN_DB_RANGE = (-6.0, 6.0)

NOISE_SNR_RANGE = (20.0, 35.0)

MAX_SHIFT_MS = 100

SILENCE_THRESHOLD_DB = -40.0

SILENCE_NOISE_DB_RANGE = (-60.0, -45.0)

SILENCE_FRAME_MS = 20

EPSILON = 1e-12


def get_augmentation_configuration():
    return {
        "augmentation_probability": AUGMENTATION_PROBABILITY,
        "gain_probability": GAIN_PROBABILITY,
        "noise_probability": NOISE_PROBABILITY,
        "shift_probability": SHIFT_PROBABILITY,
        "silence_probability": SILENCE_PROBABILITY,
        "gain_db_range": list(GAIN_DB_RANGE),
        "noise_snr_range": list(NOISE_SNR_RANGE),
        "maximum_shift_ms": MAX_SHIFT_MS,
        "silence_threshold_db": SILENCE_THRESHOLD_DB,
        "silence_noise_db_range": list(
            SILENCE_NOISE_DB_RANGE
        ),
        "silence_frame_ms": SILENCE_FRAME_MS,
        "preserve_segment_length": True,
        "preserve_valid_samples": True,
        "preserve_artificial_padding": True,
        "temporal_shift_wraparound": False,
        "validation_augmentation": False,
    }


def calculate_rms(waveform):
    values = np.asarray(
        waveform,
        dtype=np.float64,
    )

    return float(
        np.sqrt(
            np.mean(
                np.square(values)
            )
        )
    )


class AudioAugmenter:
    def __init__(
        self,
        probability=AUGMENTATION_PROBABILITY,
    ):
        if not np.isfinite(probability):
            raise ValueError(
                "Invalid augmentation probability."
            )

        if not 0 <= probability <= 1:
            raise ValueError(
                "Augmentation probability must be between zero and one."
            )

        self.probability = float(
            probability
        )

    def validate_input(
        self,
        waveform,
        valid_samples,
    ):
        if not isinstance(
            waveform,
            np.ndarray,
        ):
            raise TypeError(
                "Expected a NumPy waveform."
            )

        if waveform.ndim != 1:
            raise ValueError(
                "Expected mono waveform."
            )

        if waveform.shape != (NUM_SAMPLES,):
            raise ValueError(
                "Unexpected waveform dimensions."
            )

        if not np.isfinite(waveform).all():
            raise ValueError(
                "Non-finite waveform values."
            )

        if not isinstance(
            valid_samples,
            (int, np.integer),
        ):
            raise ValueError(
                "Valid sample count must be an integer."
            )

        if not 0 < valid_samples <= NUM_SAMPLES:
            raise ValueError(
                "Invalid valid sample count."
            )

        if np.any(
            waveform[valid_samples:] != 0
        ):
            raise ValueError(
                "Expected zero-valued artificial padding."
            )

        if not np.any(
            waveform[:valid_samples]
        ):
            raise ValueError(
                "Completely silent audio segment."
            )

    def apply_gain(
        self,
        waveform,
        generator,
    ):
        gain_db = float(
            generator.uniform(
                *GAIN_DB_RANGE
            )
        )

        gain_factor = (
            10.0 ** (gain_db / 20.0)
        )

        output = np.asarray(
            waveform * gain_factor,
            dtype=np.float32,
        )

        return output, {
            "name": "gain",
            "gain_db": gain_db,
        }

    def apply_noise(
        self,
        waveform,
        generator,
    ):
        snr_db = float(
            generator.uniform(
                *NOISE_SNR_RANGE
            )
        )

        signal_rms = calculate_rms(
            waveform
        )

        if signal_rms <= EPSILON:
            return waveform.copy(), None

        noise = generator.standard_normal(
            len(waveform)
        ).astype(np.float32)

        noise_rms = calculate_rms(noise)

        target_noise_rms = (
            signal_rms
            / 10.0 ** (snr_db / 20.0)
        )

        noise *= (
            target_noise_rms
            / max(noise_rms, EPSILON)
        )

        output = waveform + noise

        return output, {
            "name": "gaussian_noise",
            "target_snr_db": snr_db,
        }

    def apply_shift(
        self,
        waveform,
        generator,
    ):
        maximum_shift = min(
            int(
                SAMPLE_RATE
                * MAX_SHIFT_MS
                / 1000
            ),
            len(waveform) // 10,
        )

        if maximum_shift < 1:
            return waveform.copy(), None

        shift = int(
            generator.integers(
                -maximum_shift,
                maximum_shift + 1,
            )
        )

        if shift == 0:
            return waveform.copy(), None

        output = np.zeros_like(
            waveform
        )

        if shift > 0:
            output[shift:] = waveform[:-shift]

        else:
            amount = abs(shift)

            output[:-amount] = waveform[amount:]

        if not np.any(output):
            return waveform.copy(), None

        return output, {
            "name": "temporal_shift",
            "shift_samples": shift,
            "shift_ms": (
                shift
                * 1000.0
                / SAMPLE_RATE
            ),
        }

    def apply_silence_perturbation(
        self,
        waveform,
        generator,
    ):
        frame_size = max(
            1,
            int(
                SAMPLE_RATE
                * SILENCE_FRAME_MS
                / 1000
            ),
        )

        frame_count = (
            len(waveform)
            + frame_size
            - 1
        ) // frame_size

        frame_rms = np.zeros(
            frame_count,
            dtype=np.float64,
        )

        for index in range(frame_count):
            start = index * frame_size

            end = min(
                start + frame_size,
                len(waveform),
            )

            frame_rms[index] = calculate_rms(
                waveform[start:end]
            )

        maximum_rms = float(
            frame_rms.max()
        )

        if maximum_rms <= EPSILON:
            return waveform.copy(), None

        threshold = (
            maximum_rms
            * 10.0 ** (
                SILENCE_THRESHOLD_DB / 20.0
            )
        )

        low_energy_frames = (
            frame_rms <= threshold
        )

        sample_mask = np.repeat(
            low_energy_frames,
            frame_size,
        )[:len(waveform)]

        affected_samples = int(
            sample_mask.sum()
        )

        if affected_samples == 0:
            return waveform.copy(), None

        noise_db = float(
            generator.uniform(
                *SILENCE_NOISE_DB_RANGE
            )
        )

        noise_rms = (
            maximum_rms
            * 10.0 ** (noise_db / 20.0)
        )

        noise = generator.standard_normal(
            affected_samples
        ).astype(np.float32)

        measured_rms = calculate_rms(
            noise
        )

        noise *= (
            noise_rms
            / max(measured_rms, EPSILON)
        )

        output = waveform.copy()

        output[sample_mask] += noise

        return output, {
            "name": "low_energy_perturbation",
            "noise_relative_db": noise_db,
            "affected_samples": affected_samples,
            "affected_ratio": (
                affected_samples
                / len(waveform)
            ),
        }

    def augment(
        self,
        waveform,
        valid_samples,
        generator,
    ):
        self.validate_input(
            waveform,
            valid_samples,
        )

        output = np.ascontiguousarray(
            waveform.copy(),
            dtype=np.float32,
        )

        metadata = {
            "augmentation_selected": False,
            "applied": False,
            "operations": [],
            "valid_samples": int(
                valid_samples
            ),
            "padded_samples": int(
                NUM_SAMPLES - valid_samples
            ),
            "peak_rescaled": False,
        }

        if generator.random() >= self.probability:
            return output, metadata

        metadata["augmentation_selected"] = True

        valid = output[
            :valid_samples
        ].copy()

        operations = (
            (
                SHIFT_PROBABILITY,
                self.apply_shift,
            ),
            (
                GAIN_PROBABILITY,
                self.apply_gain,
            ),
            (
                SILENCE_PROBABILITY,
                self.apply_silence_perturbation,
            ),
            (
                NOISE_PROBABILITY,
                self.apply_noise,
            ),
        )

        for probability, operation in operations:
            if generator.random() >= probability:
                continue

            valid, details = operation(
                valid,
                generator,
            )

            if details is not None:
                metadata["operations"].append(
                    details
                )

        if not metadata["operations"]:
            return output, metadata

        peak = float(
            np.max(
                np.abs(valid)
            )
        )

        if peak > 1.0:
            valid = valid / peak

            metadata["peak_rescaled"] = True

        output[:valid_samples] = valid

        output[valid_samples:] = 0.0

        if not np.isfinite(output).all():
            raise RuntimeError(
                "Non-finite augmented waveform."
            )

        if not np.any(
            output[:valid_samples]
        ):
            raise RuntimeError(
                "Augmentation produced a silent waveform."
            )

        if np.any(
            output[valid_samples:] != 0
        ):
            raise RuntimeError(
                "Artificial padding was modified."
            )

        metadata["applied"] = True

        return np.ascontiguousarray(
            output,
            dtype=np.float32,
        ), metadata