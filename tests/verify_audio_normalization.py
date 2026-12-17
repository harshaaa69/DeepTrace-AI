import csv
import time

from collections import Counter

import numpy as np

from tqdm import tqdm

from ml.audio.config import (
    MANIFEST_DIR,
    FEATURE_DIR,
    AUDIO_MANIFESTS,
    N_MELS,
    NUM_SAMPLES,
    SPECTROGRAM_FRAMES,
    SEED,
)

from ml.audio.normalization import (
    AudioNormalizer,
    get_valid_frame_count,
    create_valid_frame_mask,
)

from ml.data.compute_audio_normalization import (
    get_file_hash,
)


CHUNK_SIZE = 128


def load_records(split):
    path = (
        MANIFEST_DIR
        / f"audio_features_{split}.csv"
    )

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def verify_mask():
    cases = (
        (1, 1),
        (160, 1),
        (161, 2),
        (8000, 50),
        (32000, 200),
        (NUM_SAMPLES, 400),
    )

    for samples, expected in cases:
        count = get_valid_frame_count(
            samples
        )

        mask = create_valid_frame_mask(
            samples
        )

        assert count == expected

        assert mask.shape == (
            SPECTROGRAM_FRAMES,
        )

        assert int(mask.sum()) == expected

        assert mask[:expected].all()

        assert not mask[expected:].any()

    print("Valid Frame Mask Verification: PASSED")


def verify_provenance(normalizer):
    configuration = (
        normalizer.configuration
    )

    manifest_path = (
        MANIFEST_DIR / "audio_features_train.csv"
    )

    assert configuration["dataset_split"] == "train"

    assert (
        configuration["training_manifest_sha256"]
        == get_file_hash(manifest_path)
    )

    assert (
        configuration["training_source_manifest_sha256"]
        == get_file_hash(AUDIO_MANIFESTS["train"])
    )

    print("Training Statistics Provenance: PASSED")


def verify_training_statistics(normalizer):
    records = load_records("train")

    array = np.load(
        FEATURE_DIR / "train" / "spectrograms.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    recording_counts = Counter(
        record["audio_id"]
        for record in records
    )

    weighted_sum = np.zeros(
        N_MELS,
        dtype=np.float64,
    )

    weighted_square_sum = np.zeros(
        N_MELS,
        dtype=np.float64,
    )

    total_weight = 0.0

    verified = 0

    for start in tqdm(
        range(0, len(records), CHUNK_SIZE),
        desc="Verifying Normalized Training Features",
    ):
        end = min(
            start + CHUNK_SIZE,
            len(records),
        )

        for index in range(start, end):
            record = records[index]

            valid_samples = int(
                record["valid_samples"]
            )

            valid_frames = get_valid_frame_count(
                valid_samples
            )

            weight = 1.0 / recording_counts[
                record["audio_id"]
            ]

            feature = normalizer.normalize(
                array[index],
                valid_samples,
            )

            assert feature.shape == (
                N_MELS,
                SPECTROGRAM_FRAMES,
            )

            assert feature.dtype == np.float32

            assert np.isfinite(feature).all()

            assert np.all(
                feature[:, valid_frames:] == 0.0
            )

            valid_feature = np.asarray(
                feature[:, :valid_frames],
                dtype=np.float64,
            )

            weighted_sum += (
                valid_feature.mean(axis=1)
                * weight
            )

            weighted_square_sum += (
                np.square(valid_feature).mean(axis=1)
                * weight
            )

            total_weight += weight

            verified += 1

    mean = weighted_sum / total_weight

    variance = (
        weighted_square_sum / total_weight
        - np.square(mean)
    )

    std = np.sqrt(
        np.maximum(variance, 0.0)
    )

    maximum_mean_error = float(
        np.max(np.abs(mean))
    )

    maximum_std_error = float(
        np.max(np.abs(std - 1.0))
    )

    assert maximum_mean_error < 1e-5
    assert maximum_std_error < 1e-5

    print("=" * 72)
    print(f"Verified Training Spectrograms: {verified}")

    print(
        f"Maximum Absolute Mean Error: "
        f"{maximum_mean_error:.10f}"
    )

    print(
        f"Maximum Standard Deviation Error: "
        f"{maximum_std_error:.10f}"
    )

    print(
        "Training Standardization Verification: PASSED"
    )


def verify_non_training_features(normalizer):
    generator = np.random.default_rng(
        SEED
    )

    for split in ("dev", "eval"):
        records = load_records(
            split
        )

        array = np.load(
            FEATURE_DIR
            / split
            / "spectrograms.npy",
            mmap_mode="r",
            allow_pickle=False,
        )

        selected_indices = generator.choice(
            len(records),
            size=10,
            replace=False,
        )

        for index in selected_indices:
            record = records[int(index)]

            valid_samples = int(
                record["valid_samples"]
            )

            feature = normalizer.normalize(
                array[int(index)],
                valid_samples,
            )

            valid_frames = get_valid_frame_count(
                valid_samples
            )

            assert feature.shape == (
                N_MELS,
                SPECTROGRAM_FRAMES,
            )

            assert feature.dtype == np.float32

            assert np.isfinite(feature).all()

            assert np.all(
                feature[:, valid_frames:] == 0.0
            )

        print(
            f"{split.upper()} Frozen Normalization "
            f"| Samples: 10 | PASSED"
        )


def verify_invalid_inputs(normalizer):
    feature = np.ones(
        (N_MELS, SPECTROGRAM_FRAMES),
        dtype=np.float32,
    )

    cases = (
        (feature, 0),
        (feature, NUM_SAMPLES + 1),
        (feature[:, :-1], NUM_SAMPLES),
        (feature * np.nan, NUM_SAMPLES),
    )

    for spectrogram, samples in cases:
        try:
            normalizer.normalize(
                spectrogram,
                samples,
            )

        except ValueError:
            continue

        raise AssertionError(
            "Invalid normalization input was accepted."
        )

    print("Invalid Input Verification: PASSED")


def main():
    start_time = time.perf_counter()

    print(
        "DeepTrace AI - Audio Normalization Verification"
    )

    print("=" * 72)

    normalizer = AudioNormalizer()

    print("Statistics Source: Training")
    print(f"Mean Dimensions: {normalizer.mean.shape}")
    print(f"Std Dimensions: {normalizer.std.shape}")

    verify_mask()

    verify_provenance(
        normalizer
    )

    verify_training_statistics(
        normalizer
    )

    verify_non_training_features(
        normalizer
    )

    verify_invalid_inputs(
        normalizer
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    print("=" * 72)
    print("Audio Normalization Verification Summary")
    print("=" * 72)
    print("Training Spectrograms: 34036")
    print("Development Verification Samples: 10")
    print("Evaluation Verification Samples: 10")
    print("Artificial Padding Mask: PASSED")
    print("Training Statistics Provenance: PASSED")
    print(f"Total Verification Duration: {elapsed:.3f}s")
    print("Audio Normalization Verification: PASSED")


if __name__ == "__main__":
    main()