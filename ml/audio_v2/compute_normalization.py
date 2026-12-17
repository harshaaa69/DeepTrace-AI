import argparse
import csv
import json
import time

from collections import Counter

import numpy as np

from tqdm import tqdm

from ml.audio.config import FEATURE_MANIFESTS

from ml.audio_v2.config import (
    ROOT,
    REPORT_DIR,
    ATTACKS,
    LFCC_FEATURE_DIR,
    SPECTROGRAM_FRAMES,
)

from ml.audio_v2.prepare_folds import FOLD_DIR

from ml.audio_v2.extract_features import get_file_hash

from ml.audio_v2.normalization import (
    FEATURE_DIMENSIONS,
    MINIMUM_STD,
    NORMALIZATION_METHOD,
    PADDING_POLICY,
    get_representation_configuration,
    get_valid_frame_count,
    FoldAudioNormalizer,
)


NORMALIZATION_DIR = (
    REPORT_DIR / "normalization"
)

CHUNK_SIZE = 128

FOLD_NAMES = (
    *(
        f"holdout_{attack}"
        for attack in ATTACKS
    ),
    "full",
)

REPRESENTATIONS = (
    "log_mel",
    "lfcc",
)


def read_json(path):
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def write_json(path, content):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            content,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_path.replace(path)


def load_fold(fold_name):
    if fold_name not in FOLD_NAMES:
        raise ValueError(
            "Invalid fold name."
        )

    configuration = read_json(
        FOLD_DIR
        / fold_name
        / "fold_config.json"
    )

    if configuration["fold"] != fold_name:
        raise RuntimeError(
            "Fold configuration mismatch."
        )

    if configuration["evaluation_partition_used"] is not False:
        raise RuntimeError(
            "Evaluation partition contamination."
        )

    manifest_path = (
        ROOT
        / configuration["training_manifest"]["path"]
    )

    manifest_hash = get_file_hash(
        manifest_path
    )

    if (
        manifest_hash
        != configuration["training_manifest"]["sha256"]
    ):
        raise RuntimeError(
            "Training manifest fingerprint mismatch."
        )

    with manifest_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        records = list(csv.DictReader(file))

    if len(records) != configuration["training"]["segments"]:
        raise RuntimeError(
            "Unexpected training segment count."
        )

    audio_ids = {
        record["audio_id"]
        for record in records
    }

    if len(audio_ids) != configuration["training"]["recordings"]:
        raise RuntimeError(
            "Unexpected training recording count."
        )

    if any(
        record["split"] != "train"
        for record in records
    ):
        raise RuntimeError(
            "Non-training record detected."
        )

    attacks = {
        record["attack_id"]
        for record in records
        if int(record["label"]) == 1
    }

    expected_attacks = set(
        configuration["separation"]["training_attacks"]
    )

    if attacks != expected_attacks:
        raise RuntimeError(
            "Unexpected training attacks."
        )

    held_out_attack = configuration[
        "held_out_attack"
    ]

    if held_out_attack in attacks:
        raise RuntimeError(
            "Held-out attack contamination."
        )

    indices = [
        int(record["feature_index"])
        for record in records
    ]

    if len(indices) != len(set(indices)):
        raise RuntimeError(
            "Duplicate feature indices."
        )

    recording_counts = Counter(
        record["audio_id"]
        for record in records
    )

    for record in records:
        segment_count = recording_counts[
            record["audio_id"]
        ]

        if (
            int(record["recording_segment_count"])
            != segment_count
        ):
            raise RuntimeError(
                "Incomplete recording segment coverage."
            )

        if not np.isclose(
            float(record["recording_weight"]),
            1.0 / segment_count,
            rtol=0,
            atol=1e-8,
        ):
            raise RuntimeError(
                "Recording weight mismatch."
            )

    return configuration, records


def open_feature_array(records, representation):
    path_field = {
        "log_mel": "log_mel_feature_path",
        "lfcc": "lfcc_feature_path",
    }[representation]

    paths = {
        record[path_field]
        for record in records
    }

    if len(paths) != 1:
        raise RuntimeError(
            "Expected a single training feature array."
        )

    relative_path = paths.pop()

    path = ROOT / relative_path

    if representation == "lfcc":
        expected_path = (
            LFCC_FEATURE_DIR
            / "train"
            / "features.npy"
        )

    else:
        with FEATURE_MANIFESTS["train"].open(
            "r",
            encoding="utf-8",
            newline="",
        ) as file:
            first_record = next(
                csv.DictReader(file)
            )

        expected_path = (
            ROOT
            / first_record["feature_path"]
        )

    if path.resolve() != expected_path.resolve():
        raise RuntimeError(
            "Unexpected training feature array."
        )

    features = np.load(
        path,
        mmap_mode="r",
        allow_pickle=False,
    )

    expected_shape = (
        34036,
        FEATURE_DIMENSIONS[representation],
        SPECTROGRAM_FRAMES,
    )

    if features.shape != expected_shape:
        raise RuntimeError(
            "Unexpected stored feature shape."
        )

    if features.dtype != np.float32:
        raise RuntimeError(
            "Unexpected feature data type."
        )

    return features, relative_path


def calculate_statistics(
    records,
    features,
    representation,
    fold_name,
):
    dimension = FEATURE_DIMENSIONS[
        representation
    ]

    weighted_sum = np.zeros(
        dimension,
        dtype=np.float64,
    )

    weighted_square_sum = np.zeros(
        dimension,
        dtype=np.float64,
    )

    total_weight = 0.0

    valid_frame_total = 0

    excluded_frame_total = 0

    frame_indices = np.arange(
        SPECTROGRAM_FRAMES
    )

    for start in tqdm(
        range(0, len(records), CHUNK_SIZE),
        desc=f"{fold_name} | {representation}",
    ):
        batch_records = records[
            start:start + CHUNK_SIZE
        ]

        feature_indices = np.asarray(
            [
                int(record["feature_index"])
                for record in batch_records
            ],
            dtype=np.int64,
        )

        if (
            np.any(feature_indices < 0)
            or np.any(feature_indices >= len(features))
        ):
            raise RuntimeError(
                "Feature index outside array bounds."
            )

        chunk = np.asarray(
            features[feature_indices],
            dtype=np.float64,
        )

        if not np.isfinite(chunk).all():
            raise RuntimeError(
                "Non-finite training features."
            )

        valid_counts = np.asarray(
            [
                get_valid_frame_count(
                    int(record["valid_samples"])
                )
                for record in batch_records
            ],
            dtype=np.int64,
        )

        recording_weights = np.asarray(
            [
                float(record["recording_weight"])
                for record in batch_records
            ],
            dtype=np.float64,
        )

        valid_mask = (
            frame_indices[None, :]
            < valid_counts[:, None]
        )

        frame_weights = (
            recording_weights[:, None]
            / valid_counts[:, None]
        ) * valid_mask

        weighted_sum += np.einsum(
            "nct,nt->c",
            chunk,
            frame_weights,
        )

        weighted_square_sum += np.einsum(
            "nct,nct,nt->c",
            chunk,
            chunk,
            frame_weights,
        )

        total_weight += float(
            frame_weights.sum()
        )

        valid_frame_total += int(
            valid_counts.sum()
        )

        excluded_frame_total += int(
            len(batch_records)
            * SPECTROGRAM_FRAMES
            - valid_counts.sum()
        )

    expected_weight = len(
        {
            record["audio_id"]
            for record in records
        }
    )

    if not np.isclose(
        total_weight,
        expected_weight,
        rtol=0,
        atol=1e-5,
    ):
        raise RuntimeError(
            "Total recording weight mismatch."
        )

    mean = weighted_sum / total_weight

    variance = (
        weighted_square_sum / total_weight
        - np.square(mean)
    )

    if np.any(variance < -1e-8):
        raise RuntimeError(
            "Negative feature variance."
        )

    standard_deviation = np.maximum(
        np.sqrt(
            np.maximum(variance, 0.0)
        ),
        MINIMUM_STD,
    )

    if not np.isfinite(mean).all():
        raise RuntimeError(
            "Non-finite calculated mean."
        )

    if not np.isfinite(
        standard_deviation
    ).all():
        raise RuntimeError(
            "Non-finite calculated standard deviation."
        )

    return {
        "mean": mean.tolist(),
        "standard_deviation": (
            standard_deviation.tolist()
        ),
        "total_recording_weight": total_weight,
        "valid_frames": valid_frame_total,
        "excluded_frames": excluded_frame_total,
    }


def verify_saved_configuration(
    path,
    representation,
    fold_name,
    configuration,
    records,
    features,
):
    normalizer = FoldAudioNormalizer(
        configuration_path=path,
        representation=representation,
        fold_name=fold_name,
        training_manifest_sha256=(
            configuration["training_manifest"]["sha256"]
        ),
    )

    selected_indices = np.linspace(
        0,
        len(records) - 1,
        num=min(20, len(records)),
        dtype=np.int64,
    )

    verified = 0

    for index in selected_indices:
        record = records[int(index)]

        original_features = features[
            int(record["feature_index"])
        ]

        normalized, mask = normalizer.normalize(
            original_features,
            int(record["valid_samples"]),
        )

        if normalized.shape != original_features.shape:
            raise RuntimeError(
                "Normalized feature dimension mismatch."
            )

        if normalized.dtype != np.float32:
            raise RuntimeError(
                "Unexpected normalized feature data type."
            )

        if not np.isfinite(normalized).all():
            raise RuntimeError(
                "Invalid normalized feature values."
            )

        if mask.dtype != np.bool_:
            raise RuntimeError(
                "Invalid frame mask data type."
            )

        if np.any(normalized[:, ~mask] != 0):
            raise RuntimeError(
                "Normalized padding verification failed."
            )

        verified += 1

    return verified


def compute_fold_normalization(
    fold_name,
    representation,
    smoke,
):
    start_time = time.perf_counter()

    configuration, records = load_fold(
        fold_name
    )

    features, feature_path = open_feature_array(
        records,
        representation,
    )

    print("=" * 78)
    print(f"Fold: {fold_name}")
    print(f"Representation: {representation}")

    print(
        f"Held-Out Attack: "
        f"{configuration['held_out_attack'] or 'None'}"
    )

    print(
        f"Training Attacks: "
        f"{configuration['separation']['training_attacks']}"
    )

    print(
        f"Training Recordings: "
        f"{configuration['training']['recordings']}"
    )

    print(f"Training Segments: {len(records)}")
    print("Training Manifest Fingerprint: PASSED")
    print("Held-Out Attack Exclusion: PASSED")

    statistics = calculate_statistics(
        records,
        features,
        representation,
        fold_name,
    )

    mean = np.asarray(
        statistics["mean"]
    )

    standard_deviation = np.asarray(
        statistics["standard_deviation"]
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    result = {
        "fold": fold_name,
        "representation": representation,
        "held_out_attack": (
            configuration["held_out_attack"]
        ),
        "dataset_split": "train",
        "training_attacks": (
            configuration["separation"]["training_attacks"]
        ),
        "training_recordings": (
            configuration["training"]["recordings"]
        ),
        "training_segments": len(records),
        "training_manifest_sha256": (
            configuration["training_manifest"]["sha256"]
        ),
        "training_feature_path": feature_path,
        "feature_configuration": (
            get_representation_configuration(
                representation
            )
        ),
        "normalization_method": NORMALIZATION_METHOD,
        "padding_policy": PADDING_POLICY,
        "normalized_padding_value": 0.0,
        "minimum_standard_deviation": MINIMUM_STD,
        "evaluation_partition_used": False,
        **statistics,
        "calculation_seconds": elapsed,
    }

    print(
        f"Mean Range: "
        f"{mean.min():.6f} to {mean.max():.6f}"
    )

    print(
        f"Standard Deviation Range: "
        f"{standard_deviation.min():.6f} "
        f"to {standard_deviation.max():.6f}"
    )

    print(
        f"Total Recording Weight: "
        f"{statistics['total_recording_weight']:.6f}"
    )

    print(
        f"Valid Frames: "
        f"{statistics['valid_frames']}"
    )

    print(
        f"Excluded Frames: "
        f"{statistics['excluded_frames']}"
    )

    print("Numerical Statistics Verification: PASSED")

    if not smoke:
        path = (
            NORMALIZATION_DIR
            / fold_name
            / f"{representation}.json"
        )

        write_json(
            path,
            result,
        )

        verified = verify_saved_configuration(
            path,
            representation,
            fold_name,
            configuration,
            records,
            features,
        )

        result["verified_sample_segments"] = (
            verified
        )

        result["normalization_path"] = (
            path.relative_to(ROOT).as_posix()
        )

        result["normalization_sha256"] = (
            get_file_hash(path)
        )

        print(
            f"Verified Normalized Segments: {verified}"
        )

        print("Normalized Padding Verification: PASSED")
        print(f"Normalization Configuration: {path}")

    else:
        print("Smoke Test: No configuration written.")

    print(f"Calculation Duration: {elapsed:.3f}s")

    del features

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fold",
        choices=(*FOLD_NAMES, "all"),
        default="all",
    )

    parser.add_argument(
        "--representation",
        choices=(*REPRESENTATIONS, "all"),
        default="all",
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    if args.smoke:
        folds = (
            ("holdout_A01",)
            if args.fold == "all"
            else (args.fold,)
        )

    else:
        folds = (
            FOLD_NAMES
            if args.fold == "all"
            else (args.fold,)
        )

    representations = (
        REPRESENTATIONS
        if args.representation == "all"
        else (args.representation,)
    )

    print(
        "DeepTrace AI - Audio V2 Fold Normalization"
    )

    print("=" * 78)

    print(
        f"Mode: "
        f"{'Smoke Test' if args.smoke else 'Full Calculation'}"
    )

    print(f"Folds: {', '.join(folds)}")

    print(
        f"Representations: "
        f"{', '.join(representations)}"
    )

    print("Data Source: Eligible Training Records Only")
    print("Validation Features Used: False")
    print("Evaluation Partition Used: False")
    print("Recording-Balanced Statistics: Enabled")
    print("Padding Frame Exclusion: Enabled")
    print("Normalized Feature Array Storage: None")
    print("=" * 78)

    start_time = time.perf_counter()

    results = []

    for fold_name in folds:
        for representation in representations:
            result = compute_fold_normalization(
                fold_name,
                representation,
                args.smoke,
            )

            results.append(result)

    elapsed = (
        time.perf_counter() - start_time
    )

    print("=" * 78)
    print("Fold Normalization Summary")
    print("=" * 78)

    print(
        f"Completed Configurations: "
        f"{len(results)}"
    )

    print("Validation Features Used: False")
    print("Evaluation Partition Used: False")

    print(
        f"Total Processing Duration: "
        f"{elapsed:.3f}s"
    )

    if not args.smoke:
        summary = {
            "normalization_method": (
                NORMALIZATION_METHOD
            ),
            "padding_policy": PADDING_POLICY,
            "completed_configurations": len(
                results
            ),
            "validation_features_used": False,
            "evaluation_partition_used": False,
            "total_processing_seconds": elapsed,
            "configurations": results,
        }

        path = (
            NORMALIZATION_DIR
            / (
                f"normalization_summary_"
                f"{args.fold}_"
                f"{args.representation}.json"
            )
        )

        write_json(
            path,
            summary,
        )

        print(f"Normalization Summary: {path}")

    else:
        print("Smoke Test: No reports written.")

    print("Fold Normalization: COMPLETED")


if __name__ == "__main__":
    main()