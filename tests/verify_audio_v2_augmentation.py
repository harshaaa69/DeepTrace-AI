import time

from collections import Counter

import numpy as np

from ml.audio.preprocessing import (
    AudioPreprocessor,
)

from ml.audio_v2.config import (
    SAMPLE_RATE,
    NUM_SAMPLES,
    SPECTROGRAM_FRAMES,
    LFCC_COEFFICIENTS,
    SEED,
)

from ml.audio_v2.lfcc import LFCCExtractor

from ml.audio_v2.extract_features import (
    load_manifest,
    load_waveform,
    prepare_segment,
    select_smoke_recordings,
)

from ml.audio_v2.augmentation import (
    AudioAugmenter,
    calculate_rms,
    GAIN_DB_RANGE,
    NOISE_SNR_RANGE,
    MAX_SHIFT_MS,
)


def create_synthetic_waveform():
    valid_samples = 40000

    waveform = np.zeros(
        NUM_SAMPLES,
        dtype=np.float32,
    )

    signal_start = 8000

    signal_end = 32000

    times = (
        np.arange(
            signal_end - signal_start,
            dtype=np.float32,
        )
        / SAMPLE_RATE
    )

    signal = (
        0.25
        * np.sin(
            2 * np.pi * 440 * times
        )
    )

    waveform[
        signal_start:signal_end
    ] = signal

    return waveform, valid_samples


def verify_gain(augmenter):
    waveform, valid_samples = (
        create_synthetic_waveform()
    )

    original = waveform[
        :valid_samples
    ]

    output, metadata = augmenter.apply_gain(
        original,
        np.random.default_rng(SEED),
    )

    expected_gain = metadata[
        "gain_db"
    ]

    actual_gain = 20.0 * np.log10(
        calculate_rms(output)
        / calculate_rms(original)
    )

    assert GAIN_DB_RANGE[0] <= expected_gain

    assert expected_gain <= GAIN_DB_RANGE[1]

    assert np.isclose(
        actual_gain,
        expected_gain,
        atol=1e-4,
    )

    print(
        f"Target Gain: {expected_gain:.6f} dB"
    )

    print(
        f"Measured Gain: {actual_gain:.6f} dB"
    )

    print("Random Gain Verification: PASSED")


def verify_noise(augmenter):
    waveform, valid_samples = (
        create_synthetic_waveform()
    )

    original = waveform[
        :valid_samples
    ]

    output, metadata = augmenter.apply_noise(
        original,
        np.random.default_rng(SEED),
    )

    assert metadata is not None

    noise = output - original

    measured_snr = 20.0 * np.log10(
        calculate_rms(original)
        / calculate_rms(noise)
    )

    target_snr = metadata[
        "target_snr_db"
    ]

    assert NOISE_SNR_RANGE[0] <= target_snr

    assert target_snr <= NOISE_SNR_RANGE[1]

    assert np.isclose(
        measured_snr,
        target_snr,
        atol=1e-4,
    )

    print(
        f"Target SNR: {target_snr:.6f} dB"
    )

    print(
        f"Measured SNR: {measured_snr:.6f} dB"
    )

    print("Gaussian Noise Verification: PASSED")


def verify_shift(augmenter):
    waveform, valid_samples = (
        create_synthetic_waveform()
    )

    original = waveform[
        :valid_samples
    ]

    output, metadata = augmenter.apply_shift(
        original,
        np.random.default_rng(SEED),
    )

    assert metadata is not None

    shift = metadata[
        "shift_samples"
    ]

    assert abs(
        metadata["shift_ms"]
    ) <= MAX_SHIFT_MS

    if shift > 0:
        assert np.all(
            output[:shift] == 0
        )

        assert np.array_equal(
            output[shift:],
            original[:-shift],
        )

    else:
        amount = abs(shift)

        assert np.all(
            output[-amount:] == 0
        )

        assert np.array_equal(
            output[:-amount],
            original[amount:],
        )

    print(
        f"Temporal Shift: "
        f"{metadata['shift_ms']:.3f} ms"
    )

    print("Temporal Shift Verification: PASSED")

    print("No Wraparound Verification: PASSED")


def verify_silence_perturbation(
    augmenter,
):
    waveform, valid_samples = (
        create_synthetic_waveform()
    )

    original = waveform[
        :valid_samples
    ]

    output, metadata = (
        augmenter.apply_silence_perturbation(
            original,
            np.random.default_rng(SEED),
        )
    )

    assert metadata is not None

    assert np.array_equal(
        original[8000:32000],
        output[8000:32000],
    )

    assert np.any(
        output[:8000] != 0
    )

    assert np.any(
        output[32000:] != 0
    )

    print(
        f"Affected Low-Energy Samples: "
        f"{metadata['affected_samples']}"
    )

    print(
        f"Affected Ratio: "
        f"{metadata['affected_ratio']:.6f}"
    )

    print("Low-Energy Perturbation: PASSED")

    print("Active Synthetic Signal Preservation: PASSED")


def verify_reproducibility(
    augmenter,
):
    waveform, valid_samples = (
        create_synthetic_waveform()
    )

    first, first_metadata = augmenter.augment(
        waveform,
        valid_samples,
        np.random.default_rng(SEED),
    )

    second, second_metadata = augmenter.augment(
        waveform,
        valid_samples,
        np.random.default_rng(SEED),
    )

    assert np.array_equal(
        first,
        second,
    )

    assert first_metadata == second_metadata

    disabled = AudioAugmenter(
        probability=0.0
    )

    unchanged, metadata = disabled.augment(
        waveform,
        valid_samples,
        np.random.default_rng(SEED),
    )

    assert np.array_equal(
        waveform,
        unchanged,
    )

    assert metadata["applied"] is False

    print("Seeded Reproducibility: PASSED")

    print("Disabled Augmentation: PASSED")


def verify_real_recordings(
    augmenter,
):
    _, grouped = load_manifest(
        "train"
    )

    selected = select_smoke_recordings(
        grouped
    )

    preprocessor = AudioPreprocessor()

    lfcc_extractor = LFCCExtractor()

    generator = np.random.default_rng(
        SEED
    )

    operation_counts = Counter()

    total_segments = 0

    augmented_segments = 0

    unchanged_segments = 0

    for audio_id, records in selected.items():
        waveform = load_waveform(
            records[0]
        )

        for record in records:
            original = prepare_segment(
                waveform,
                record,
            )

            original_copy = original.copy()

            valid_samples = int(
                record["valid_samples"]
            )

            augmented, metadata = (
                augmenter.augment(
                    original,
                    valid_samples,
                    generator,
                )
            )

            assert augmented.shape == (
                NUM_SAMPLES,
            )

            assert augmented.dtype == np.float32

            assert np.isfinite(
                augmented
            ).all()

            assert np.any(
                augmented[:valid_samples]
            )

            assert np.all(
                augmented[valid_samples:] == 0
            )

            assert np.array_equal(
                original,
                original_copy,
            )

            assert metadata["valid_samples"] == valid_samples

            assert metadata["padded_samples"] == (
                NUM_SAMPLES
                - valid_samples
            )

            if metadata["applied"]:
                augmented_segments += 1

                assert not np.array_equal(
                    original,
                    augmented,
                )

                assert float(
                    np.abs(augmented).max()
                ) <= 1.000001

            else:
                unchanged_segments += 1

                assert np.array_equal(
                    original,
                    augmented,
                )

            for operation in metadata[
                "operations"
            ]:
                operation_counts[
                    operation["name"]
                ] += 1

            log_mel = (
                preprocessor.extract_log_mel(
                    augmented
                )
            )

            lfcc = lfcc_extractor.extract(
                augmented
            )

            assert log_mel.shape == (
                128,
                SPECTROGRAM_FRAMES,
            )

            assert lfcc.shape == (
                LFCC_COEFFICIENTS,
                SPECTROGRAM_FRAMES,
            )

            assert np.isfinite(
                log_mel
            ).all()

            assert np.isfinite(
                lfcc
            ).all()

            total_segments += 1

            print(
                f"{audio_id} | "
                f"Segment {record['segment_index']} | "
                f"Applied: {metadata['applied']} | "
                f"Operations: "
                f"{[item['name'] for item in metadata['operations']]} "
                f"| PASSED"
            )

    assert augmented_segments > 0

    print("=" * 78)

    print(
        f"Verified Recordings: {len(selected)}"
    )

    print(
        f"Verified Segments: {total_segments}"
    )

    print(
        f"Augmented Segments: {augmented_segments}"
    )

    print(
        f"Unchanged Segments: {unchanged_segments}"
    )

    print(
        f"Operation Counts: {dict(operation_counts)}"
    )

    print("Original Waveform Preservation: PASSED")

    print("Artificial Padding Preservation: PASSED")

    print("Log-Mel Compatibility: PASSED")

    print("LFCC Compatibility: PASSED")


def verify_invalid_inputs(
    augmenter,
):
    waveform, valid_samples = (
        create_synthetic_waveform()
    )

    contaminated = waveform.copy()

    contaminated[
        valid_samples:
    ] = 0.5

    non_finite = waveform.copy()

    non_finite[0] = np.nan

    cases = (
        (
            waveform[:-1],
            valid_samples,
        ),
        (
            waveform,
            0,
        ),
        (
            waveform,
            NUM_SAMPLES + 1,
        ),
        (
            contaminated,
            valid_samples,
        ),
        (
            non_finite,
            valid_samples,
        ),
        (
            np.zeros_like(waveform),
            valid_samples,
        ),
    )

    for samples, count in cases:
        try:
            augmenter.augment(
                samples,
                count,
                np.random.default_rng(SEED),
            )

        except ValueError:
            continue

        raise AssertionError(
            "Invalid augmentation input accepted."
        )

    print(
        f"Rejected Invalid Inputs: {len(cases)}"
    )

    print("Invalid Input Verification: PASSED")


def main():
    start_time = time.perf_counter()

    print("DeepTrace AI - Audio V2 Augmentation Verification")

    print("=" * 78)

    print(f"Sample Rate: {SAMPLE_RATE}")

    print(f"Segment Samples: {NUM_SAMPLES}")

    print("Dataset Partition: Training Only")

    print("Evaluation Partition: Excluded")

    print("=" * 78)

    augmenter = AudioAugmenter(
        probability=1.0
    )

    verify_gain(augmenter)

    verify_noise(augmenter)

    verify_shift(augmenter)

    verify_silence_perturbation(
        augmenter
    )

    verify_reproducibility(
        augmenter
    )

    print("=" * 78)

    verify_real_recordings(
        augmenter
    )

    verify_invalid_inputs(
        augmenter
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    print("=" * 78)

    print("Audio V2 Augmentation Verification Summary")

    print("=" * 78)

    print("Waveform Augmentation: PASSED")

    print("Feature Extraction Compatibility: PASSED")

    print("Original Dataset Modification: None")

    print("Evaluation Partition Used: False")

    print("Augmented Dataset Storage: None")

    print(f"Total Duration: {elapsed:.3f}s")

    print("Audio V2 Augmentation Verification: PASSED")


if __name__ == "__main__":
    main()