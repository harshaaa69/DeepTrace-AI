import csv
import hashlib
import json
import time

from collections import Counter

import numpy as np

from tqdm import tqdm

from ml.audio.config import (
    ROOT,
    AUDIO_MANIFESTS,
    MANIFEST_DIR,
    FEATURE_DIR,
    REPORT_DIR,
    N_MELS,
    SPECTROGRAM_FRAMES,
)

from ml.audio.normalization import (
    NORMALIZATION_PATH,
    get_feature_configuration,
    get_valid_frame_count,
)


CHUNK_SIZE = 128
STD_EPSILON = 1e-6


def get_file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def load_csv(path):
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def load_training_features():
    manifest_path = (
        MANIFEST_DIR / "audio_features_train.csv"
    )

    array_path = (
        FEATURE_DIR / "train" / "spectrograms.npy"
    )

    records = load_csv(
        manifest_path
    )

    source_records = load_csv(
        AUDIO_MANIFESTS["train"]
    )

    source_ids = {
        record["audio_id"]
        for record in source_records
    }

    array = np.load(
        array_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    if array.shape != (
        len(records),
        N_MELS,
        SPECTROGRAM_FRAMES,
    ):
        raise RuntimeError(
            "Training feature array shape mismatch."
        )

    if array.dtype != np.float32:
        raise RuntimeError(
            "Unexpected training feature data type."
        )

    if not records:
        raise RuntimeError(
            "Training feature manifest is empty."
        )

    recording_counts = Counter(
        record["audio_id"]
        for record in records
    )

    if set(recording_counts) != source_ids:
        raise RuntimeError(
            "Training recording coverage mismatch."
        )

    valid_frames = []

    recording_weights = []

    relative_array_path = (
        array_path.relative_to(ROOT).as_posix()
    )

    for index, record in enumerate(records):
        if record["split"] != "train":
            raise RuntimeError(
                "Non-training feature detected."
            )

        if int(record["feature_index"]) != index:
            raise RuntimeError(
                "Training feature index mismatch."
            )

        if record["feature_path"] != relative_array_path:
            raise RuntimeError(
                "Training feature path mismatch."
            )

        segment_count = recording_counts[
            record["audio_id"]
        ]

        if (
            int(record["recording_segment_count"])
            != segment_count
        ):
            raise RuntimeError(
                "Recording segment count mismatch."
            )

        weight = float(
            record["recording_weight"]
        )

        if not np.isclose(
            weight,
            1.0 / segment_count,
            rtol=0,
            atol=1e-8,
        ):
            raise RuntimeError(
                "Invalid training recording weight."
            )

        valid_frames.append(
            get_valid_frame_count(
                int(record["valid_samples"])
            )
        )

        recording_weights.append(weight)

    return {
        "array": array,
        "array_path": array_path,
        "manifest_path": manifest_path,
        "recording_count": len(source_ids),
        "valid_frames": np.asarray(
            valid_frames,
            dtype=np.int64,
        ),
        "recording_weights": np.asarray(
            recording_weights,
            dtype=np.float64,
        ),
    }


def calculate_statistics(data):
    array = data["array"]

    valid_frames = data[
        "valid_frames"
    ]

    recording_weights = data[
        "recording_weights"
    ]

    weighted_sum = np.zeros(
        N_MELS,
        dtype=np.float64,
    )

    weighted_square_sum = np.zeros(
        N_MELS,
        dtype=np.float64,
    )

    total_weight = 0.0

    valid_frame_total = 0
    excluded_frame_total = 0

    frame_positions = np.arange(
        SPECTROGRAM_FRAMES
    )

    for start in tqdm(
        range(0, len(array), CHUNK_SIZE),
        desc="Calculating Training Statistics",
    ):
        end = min(
            start + CHUNK_SIZE,
            len(array),
        )

        features = np.asarray(
            array[start:end],
            dtype=np.float64,
        )

        if not np.isfinite(features).all():
            raise RuntimeError(
                "Non-finite training features."
            )

        counts = valid_frames[
            start:end
        ]

        weights = recording_weights[
            start:end
        ]

        mask = (
            frame_positions[None, :]
            < counts[:, None]
        )

        frame_weights = (
            mask.astype(np.float64)
            * (weights / counts)[:, None]
        )

        weighted_sum += np.einsum(
            "bmt,bt->m",
            features,
            frame_weights,
            optimize=True,
        )

        weighted_square_sum += np.einsum(
            "bmt,bt->m",
            np.square(features),
            frame_weights,
            optimize=True,
        )

        total_weight += float(
            frame_weights.sum()
        )

        valid_frame_total += int(
            counts.sum()
        )

        excluded_frame_total += int(
            mask.size - mask.sum()
        )

    if not np.isclose(
        total_weight,
        data["recording_count"],
        rtol=0,
        atol=1e-6,
    ):
        raise RuntimeError(
            "Total normalization weight mismatch."
        )

    mean = weighted_sum / total_weight

    variance = (
        weighted_square_sum / total_weight
        - np.square(mean)
    )

    variance = np.maximum(
        variance,
        0.0,
    )

    standard_deviation = np.sqrt(
        variance
    )

    if not np.isfinite(mean).all():
        raise RuntimeError(
            "Invalid normalization means."
        )

    if not np.isfinite(
        standard_deviation
    ).all():
        raise RuntimeError(
            "Invalid normalization standard deviations."
        )

    if np.any(
        standard_deviation < STD_EPSILON
    ):
        raise RuntimeError(
            "Near-constant Mel frequency band detected."
        )

    return {
        "mean": mean,
        "standard_deviation": standard_deviation,
        "total_weight": total_weight,
        "valid_frames": valid_frame_total,
        "excluded_frames": excluded_frame_total,
    }


def main():
    start_time = time.perf_counter()

    print(
        "DeepTrace AI - Audio Feature Normalization"
    )

    print("=" * 72)
    print("Statistics Source: Training Partition Only")
    print("Normalization: Per-Mel-Band Standardization")
    print("Artificial Padding: Excluded")
    print("Recording Balance: Enabled")
    print("Accumulation Data Type: Float64")
    print("=" * 72)

    data = load_training_features()

    print(
        f"Training Recordings: "
        f"{data['recording_count']}"
    )

    print(
        f"Training Spectrograms: "
        f"{len(data['array'])}"
    )

    print(
        f"Feature Array Shape: "
        f"{data['array'].shape}"
    )

    print("=" * 72)

    statistics = calculate_statistics(
        data
    )

    mean = statistics["mean"]

    standard_deviation = statistics[
        "standard_deviation"
    ]

    feature_manifest_hash = get_file_hash(
        data["manifest_path"]
    )

    source_manifest_hash = get_file_hash(
        AUDIO_MANIFESTS["train"]
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    configuration = {
        "dataset": "ASVspoof 2019 LA",
        "dataset_split": "train",
        "normalization_method": (
            "Recording-Balanced Per-Mel-Band Standardization"
        ),
        "padding_policy": (
            "Exclude frame centers outside valid audio duration"
        ),
        "normalized_padding_value": 0.0,
        "feature_configuration": (
            get_feature_configuration()
        ),
        "training_recordings": data[
            "recording_count"
        ],
        "training_spectrograms": len(
            data["array"]
        ),
        "training_feature_path": data[
            "array_path"
        ].relative_to(ROOT).as_posix(),
        "training_manifest_sha256": (
            feature_manifest_hash
        ),
        "training_source_manifest_sha256": (
            source_manifest_hash
        ),
        "total_recording_weight": (
            statistics["total_weight"]
        ),
        "valid_spectrogram_frames": (
            statistics["valid_frames"]
        ),
        "excluded_spectrogram_frames": (
            statistics["excluded_frames"]
        ),
        "mean": mean.tolist(),
        "standard_deviation": (
            standard_deviation.tolist()
        ),
        "calculation_seconds": elapsed,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = (
        NORMALIZATION_PATH.with_suffix(".tmp")
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            configuration,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_path.replace(
        NORMALIZATION_PATH
    )

    print("=" * 72)
    print("Normalization Statistics")
    print("=" * 72)

    print(f"Mean Dimensions: {mean.shape}")

    print(
        f"Standard Deviation Dimensions: "
        f"{standard_deviation.shape}"
    )

    print(
        f"Minimum Mean: "
        f"{mean.min():.6f}"
    )

    print(
        f"Maximum Mean: "
        f"{mean.max():.6f}"
    )

    print(
        f"Minimum Standard Deviation: "
        f"{standard_deviation.min():.6f}"
    )

    print(
        f"Maximum Standard Deviation: "
        f"{standard_deviation.max():.6f}"
    )

    print(
        f"Total Recording Weight: "
        f"{statistics['total_weight']:.6f}"
    )

    print(
        f"Valid Spectrogram Frames: "
        f"{statistics['valid_frames']}"
    )

    print(
        f"Excluded Spectrogram Frames: "
        f"{statistics['excluded_frames']}"
    )

    print("-" * 72)
    print("Selected Mel Band Statistics")
    print("-" * 72)

    for index in (
        0,
        15,
        31,
        63,
        95,
        127,
    ):
        print(
            f"Mel Band {index:03d} "
            f"| Mean: {mean[index]:.6f} "
            f"| Std: {standard_deviation[index]:.6f}"
        )

    print("=" * 72)
    print(f"Calculation Duration: {elapsed:.3f}s")
    print(f"Configuration: {NORMALIZATION_PATH}")
    print("Audio Normalization Statistics: COMPLETED")


if __name__ == "__main__":
    main()