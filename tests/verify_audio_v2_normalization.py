import argparse
import csv
import json
import time

import numpy as np

from tqdm import tqdm

from ml.audio_v2.config import (
    ROOT,
    REPORT_DIR,
    NUM_SAMPLES,
    HOP_LENGTH,
    SPECTROGRAM_FRAMES,
)

from ml.audio_v2.compute_normalization import (
    NORMALIZATION_DIR,
    FOLD_NAMES,
    REPRESENTATIONS,
    load_fold,
    open_feature_array,
)

from ml.audio_v2.extract_features import get_file_hash

from ml.audio_v2.normalization import (
    FEATURE_DIMENSIONS,
    get_valid_frame_count,
    create_valid_frame_mask,
    FoldAudioNormalizer,
)


CHUNK_SIZE = 128

MEAN_TOLERANCE = 1e-5

STD_TOLERANCE = 1e-5

VALIDATION_SAMPLES = 20

SUMMARY_PATH = (
    NORMALIZATION_DIR
    / "normalization_summary_all_all.json"
)

REPORT_PATH = (
    REPORT_DIR
    / "normalization_integrity_verification.json"
)


def load_summary():
    with SUMMARY_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        summary = json.load(file)

    if summary["completed_configurations"] != 14:
        raise RuntimeError(
            "Expected 14 normalization configurations."
        )

    if summary["validation_features_used"] is not False:
        raise RuntimeError(
            "Validation contamination detected."
        )

    if summary["evaluation_partition_used"] is not False:
        raise RuntimeError(
            "Evaluation contamination detected."
        )

    configurations = {}

    for item in summary["configurations"]:
        key = (
            item["fold"],
            item["representation"],
        )

        if key in configurations:
            raise RuntimeError(
                "Duplicate normalization configuration."
            )

        configurations[key] = item

    expected = {
        (fold, representation)
        for fold in FOLD_NAMES
        for representation in REPRESENTATIONS
    }

    if set(configurations) != expected:
        raise RuntimeError(
            "Incomplete normalization configurations."
        )

    print("Normalization Summary: PASSED")

    return configurations


def load_normalizer(
    fold_name,
    representation,
    fold_configuration,
    summary_item,
):
    path = (
        NORMALIZATION_DIR
        / fold_name
        / f"{representation}.json"
    )

    if (
        get_file_hash(path)
        != summary_item["normalization_sha256"]
    ):
        raise RuntimeError(
            "Normalization fingerprint mismatch."
        )

    normalizer = FoldAudioNormalizer(
        configuration_path=path,
        representation=representation,
        fold_name=fold_name,
        training_manifest_sha256=(
            fold_configuration[
                "training_manifest"
            ]["sha256"]
        ),
    )

    configuration = normalizer.configuration

    if (
        configuration["training_attacks"]
        != fold_configuration[
            "separation"
        ]["training_attacks"]
    ):
        raise RuntimeError(
            "Normalization attack configuration mismatch."
        )

    if (
        configuration["held_out_attack"]
        != fold_configuration["held_out_attack"]
    ):
        raise RuntimeError(
            "Held-out attack mismatch."
        )

    for field in (
        "mean",
        "standard_deviation",
        "training_recordings",
        "training_segments",
        "valid_frames",
        "excluded_frames",
        "total_recording_weight",
    ):
        if configuration[field] != summary_item[field]:
            raise RuntimeError(
                f"Normalization summary mismatch: {field}"
            )

    return normalizer


def verify_normalized_statistics(
    records,
    features,
    normalizer,
    fold_name,
    representation,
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

    valid_frames = 0

    excluded_frames = 0

    maximum_padding_value = 0.0

    time_indices = np.arange(
        SPECTROGRAM_FRAMES
    )

    for start in tqdm(
        range(0, len(records), CHUNK_SIZE),
        desc=f"{fold_name} | {representation}",
    ):
        batch = records[
            start:start + CHUNK_SIZE
        ]

        normalized_features = []

        valid_counts = []

        recording_weights = []

        for record in batch:
            feature_index = int(
                record["feature_index"]
            )

            if not 0 <= feature_index < len(features):
                raise RuntimeError(
                    "Feature index outside array bounds."
                )

            valid_samples = int(
                record["valid_samples"]
            )

            normalized, mask = normalizer.normalize(
                features[feature_index],
                valid_samples,
            )

            valid_count = get_valid_frame_count(
                valid_samples
            )

            if normalized.shape != (
                dimension,
                SPECTROGRAM_FRAMES,
            ):
                raise RuntimeError(
                    "Normalized feature shape mismatch."
                )

            if normalized.dtype != np.float32:
                raise RuntimeError(
                    "Unexpected normalized data type."
                )

            if mask.shape != (
                SPECTROGRAM_FRAMES,
            ):
                raise RuntimeError(
                    "Invalid frame mask dimensions."
                )

            if mask.dtype != np.bool_:
                raise RuntimeError(
                    "Invalid frame mask data type."
                )

            expected_mask = (
                time_indices * HOP_LENGTH
                < valid_samples
            )

            if not np.array_equal(
                mask,
                expected_mask,
            ):
                raise RuntimeError(
                    "Incorrect valid-frame mask."
                )

            if not np.isfinite(normalized).all():
                raise RuntimeError(
                    "Non-finite normalized features."
                )

            padded = normalized[:, ~mask]

            if padded.size:
                padding_value = float(
                    np.max(
                        np.abs(padded)
                    )
                )

                maximum_padding_value = max(
                    maximum_padding_value,
                    padding_value,
                )

                if padding_value != 0.0:
                    raise RuntimeError(
                        "Non-zero normalized padding."
                    )

            normalized_features.append(
                normalized
            )

            valid_counts.append(
                valid_count
            )

            recording_weights.append(
                float(record["recording_weight"])
            )

        values = np.asarray(
            normalized_features,
            dtype=np.float64,
        )

        counts = np.asarray(
            valid_counts,
            dtype=np.int64,
        )

        weights = np.asarray(
            recording_weights,
            dtype=np.float64,
        )

        mask = (
            time_indices[None, :]
            < counts[:, None]
        )

        frame_weights = (
            weights[:, None]
            / counts[:, None]
        ) * mask

        weighted_sum += np.einsum(
            "nct,nt->c",
            values,
            frame_weights,
        )

        weighted_square_sum += np.einsum(
            "nct,nct,nt->c",
            values,
            values,
            frame_weights,
        )

        total_weight += float(
            frame_weights.sum()
        )

        valid_frames += int(
            counts.sum()
        )

        excluded_frames += int(
            len(batch) * SPECTROGRAM_FRAMES
            - counts.sum()
        )

    mean = (
        weighted_sum / total_weight
    )

    variance = (
        weighted_square_sum / total_weight
        - np.square(mean)
    )

    standard_deviation = np.sqrt(
        np.maximum(
            variance,
            0.0,
        )
    )

    maximum_mean_error = float(
        np.max(
            np.abs(mean)
        )
    )

    maximum_std_error = float(
        np.max(
            np.abs(
                standard_deviation - 1.0
            )
        )
    )

    if maximum_mean_error > MEAN_TOLERANCE:
        raise RuntimeError(
            "Normalized mean verification failed."
        )

    if maximum_std_error > STD_TOLERANCE:
        raise RuntimeError(
            "Normalized standard deviation verification failed."
        )

    configuration = normalizer.configuration

    if valid_frames != configuration["valid_frames"]:
        raise RuntimeError(
            "Valid-frame count mismatch."
        )

    if excluded_frames != configuration["excluded_frames"]:
        raise RuntimeError(
            "Excluded-frame count mismatch."
        )

    expected_weight = configuration[
        "training_recordings"
    ]

    if not np.isclose(
        total_weight,
        expected_weight,
        rtol=0,
        atol=1e-5,
    ):
        raise RuntimeError(
            "Normalized recording weight mismatch."
        )

    print(
        f"Maximum Absolute Mean Error: "
        f"{maximum_mean_error:.12f}"
    )

    print(
        f"Maximum Standard Deviation Error: "
        f"{maximum_std_error:.12f}"
    )

    print(
        f"Maximum Padding Value: "
        f"{maximum_padding_value:.12f}"
    )

    print(
        f"Normalized Mean Range: "
        f"{mean.min():.10f} to {mean.max():.10f}"
    )

    print(
        f"Normalized Standard Deviation Range: "
        f"{standard_deviation.min():.10f} "
        f"to {standard_deviation.max():.10f}"
    )

    print("Full Normalized Statistics: PASSED")
    print("Full Padding Verification: PASSED")

    return {
        "verified_training_segments": len(records),
        "maximum_mean_error": maximum_mean_error,
        "maximum_standard_deviation_error": maximum_std_error,
        "maximum_padding_value": maximum_padding_value,
        "valid_frames": valid_frames,
        "excluded_frames": excluded_frames,
        "total_recording_weight": total_weight,
    }


def verify_validation_compatibility(
    fold_configuration,
    representation,
    normalizer,
):
    manifest_path = (
        ROOT
        / fold_configuration[
            "validation_manifest"
        ]["path"]
    )

    if (
        get_file_hash(manifest_path)
        != fold_configuration[
            "validation_manifest"
        ]["sha256"]
    ):
        raise RuntimeError(
            "Validation manifest fingerprint mismatch."
        )

    with manifest_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        records = list(
            csv.DictReader(file)
        )

    expected_count = fold_configuration[
        "validation"
    ]["segments"]

    if len(records) != expected_count:
        raise RuntimeError(
            "Validation segment count mismatch."
        )

    if any(
        record["split"] != "dev"
        for record in records
    ):
        raise RuntimeError(
            "Unexpected validation source partition."
        )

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
            "Unexpected validation feature paths."
        )

    features = np.load(
        ROOT / paths.pop(),
        mmap_mode="r",
        allow_pickle=False,
    )

    expected_shape = (
        34047,
        FEATURE_DIMENSIONS[representation],
        SPECTROGRAM_FRAMES,
    )

    if features.shape != expected_shape:
        raise RuntimeError(
            "Unexpected validation array dimensions."
        )

    if features.dtype != np.float32:
        raise RuntimeError(
            "Unexpected validation feature data type."
        )

    selected = []

    for label in (0, 1):
        candidates = [
            record
            for record in records
            if int(record["label"]) == label
        ]

        sample_count = min(
            VALIDATION_SAMPLES // 2,
            len(candidates),
        )

        indices = np.linspace(
            0,
            len(candidates) - 1,
            num=sample_count,
            dtype=np.int64,
        )

        selected.extend(
            candidates[int(index)]
            for index in indices
        )

    for record in selected:
        feature_index = int(
            record["feature_index"]
        )

        if not 0 <= feature_index < len(features):
            raise RuntimeError(
                "Invalid validation feature index."
            )

        normalized, mask = normalizer.normalize(
            features[feature_index],
            int(record["valid_samples"]),
        )

        if not np.isfinite(normalized).all():
            raise RuntimeError(
                "Invalid normalized validation features."
            )

        if np.any(
            normalized[:, ~mask] != 0
        ):
            raise RuntimeError(
                "Validation padding mismatch."
            )

    del features

    print(
        f"Verified Validation Segments: "
        f"{len(selected)}"
    )

    print("Validation Compatibility: PASSED")

    return len(selected)


def verify_invalid_configurations(
    fold_name,
    representation,
    fold_configuration,
):
    path = (
        NORMALIZATION_DIR
        / fold_name
        / f"{representation}.json"
    )

    correct_hash = fold_configuration[
        "training_manifest"
    ]["sha256"]

    wrong_fold = (
        "full"
        if fold_name != "full"
        else "holdout_A01"
    )

    wrong_representation = (
        "lfcc"
        if representation == "log_mel"
        else "log_mel"
    )

    invalid_cases = (
        {
            "representation": representation,
            "fold_name": wrong_fold,
            "training_manifest_sha256": correct_hash,
        },
        {
            "representation": wrong_representation,
            "fold_name": fold_name,
            "training_manifest_sha256": correct_hash,
        },
        {
            "representation": representation,
            "fold_name": fold_name,
            "training_manifest_sha256": "0" * 64,
        },
    )

    for parameters in invalid_cases:
        try:
            FoldAudioNormalizer(
                configuration_path=path,
                **parameters,
            )

        except (RuntimeError, ValueError):
            continue

        raise RuntimeError(
            "Invalid normalization configuration accepted."
        )

    print("Invalid Configuration Rejection: PASSED")

    return len(invalid_cases)


def verify_mask_boundaries():
    cases = (
        (1, 1),
        (159, 1),
        (160, 1),
        (161, 2),
        (320, 2),
        (NUM_SAMPLES - 1, 400),
        (NUM_SAMPLES, 400),
    )

    for valid_samples, expected_count in cases:
        count = get_valid_frame_count(
            valid_samples
        )

        mask = create_valid_frame_mask(
            valid_samples
        )

        if count != expected_count:
            raise RuntimeError(
                "Unexpected valid-frame boundary."
            )

        if int(mask.sum()) != expected_count:
            raise RuntimeError(
                "Frame mask boundary mismatch."
            )

    for invalid_samples in (
        -1,
        0,
        NUM_SAMPLES + 1,
    ):
        try:
            get_valid_frame_count(
                invalid_samples
            )

        except ValueError:
            continue

        raise RuntimeError(
            "Invalid sample count accepted."
        )

    print("Valid-Frame Mask Boundaries: PASSED")


def verify_configuration(
    fold_name,
    representation,
    summary_item,
):
    start_time = time.perf_counter()

    fold_configuration, records = load_fold(
        fold_name
    )

    normalizer = load_normalizer(
        fold_name,
        representation,
        fold_configuration,
        summary_item,
    )

    features, _ = open_feature_array(
        records,
        representation,
    )

    print("=" * 78)
    print(f"Fold: {fold_name}")
    print(f"Representation: {representation}")

    print(
        f"Held-Out Attack: "
        f"{fold_configuration['held_out_attack'] or 'None'}"
    )

    print(f"Training Segments: {len(records)}")
    print("Configuration Fingerprint: PASSED")
    print("Training Manifest Verification: PASSED")

    statistics = verify_normalized_statistics(
        records,
        features,
        normalizer,
        fold_name,
        representation,
    )

    del features

    validation_count = (
        verify_validation_compatibility(
            fold_configuration,
            representation,
            normalizer,
        )
    )

    rejected_cases = (
        verify_invalid_configurations(
            fold_name,
            representation,
            fold_configuration,
        )
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    print(f"Verification Duration: {elapsed:.3f}s")

    return {
        "fold": fold_name,
        "representation": representation,
        "held_out_attack": (
            fold_configuration["held_out_attack"]
        ),
        "normalization_sha256": (
            summary_item["normalization_sha256"]
        ),
        **statistics,
        "verified_validation_segments": (
            validation_count
        ),
        "rejected_invalid_configurations": (
            rejected_cases
        ),
        "verification_seconds": elapsed,
        "verification_status": "passed",
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    start_time = time.perf_counter()

    print(
        "DeepTrace AI - Audio V2 Normalization Integrity"
    )

    print("=" * 78)

    print(
        f"Mode: "
        f"{'Smoke Test' if args.smoke else 'Full Verification'}"
    )

    print("Evaluation Partition: Excluded")

    print(
        f"Mean Tolerance: "
        f"{MEAN_TOLERANCE}"
    )

    print(
        f"Standard Deviation Tolerance: "
        f"{STD_TOLERANCE}"
    )

    configurations = load_summary()

    verify_mask_boundaries()

    if args.smoke:
        keys = [
            ("holdout_A01", "log_mel"),
            ("holdout_A01", "lfcc"),
        ]

    else:
        keys = [
            (fold, representation)
            for fold in FOLD_NAMES
            for representation in REPRESENTATIONS
        ]

    results = []

    for fold_name, representation in keys:
        result = verify_configuration(
            fold_name,
            representation,
            configurations[
                (fold_name, representation)
            ],
        )

        results.append(result)

    elapsed = (
        time.perf_counter() - start_time
    )

    report = {
        "mode": (
            "smoke"
            if args.smoke
            else "full"
        ),
        "verified_configurations": len(results),
        "verified_training_segment_instances": sum(
            item["verified_training_segments"]
            for item in results
        ),
        "verified_validation_segment_instances": sum(
            item["verified_validation_segments"]
            for item in results
        ),
        "maximum_mean_error": max(
            item["maximum_mean_error"]
            for item in results
        ),
        "maximum_standard_deviation_error": max(
            item["maximum_standard_deviation_error"]
            for item in results
        ),
        "maximum_padding_value": max(
            item["maximum_padding_value"]
            for item in results
        ),
        "rejected_invalid_configurations": sum(
            item["rejected_invalid_configurations"]
            for item in results
        ),
        "validation_used_for_fitting": False,
        "evaluation_partition_used": False,
        "verification_seconds": elapsed,
        "verification_status": "passed",
        "configurations": results,
    }

    print("=" * 78)
    print("Normalization Integrity Summary")
    print("=" * 78)

    print(
        f"Verified Configurations: "
        f"{report['verified_configurations']}"
    )

    print(
        f"Verified Training Segment Instances: "
        f"{report['verified_training_segment_instances']}"
    )

    print(
        f"Verified Validation Segment Instances: "
        f"{report['verified_validation_segment_instances']}"
    )

    print(
        f"Maximum Mean Error: "
        f"{report['maximum_mean_error']:.12f}"
    )

    print(
        f"Maximum Standard Deviation Error: "
        f"{report['maximum_standard_deviation_error']:.12f}"
    )

    print(
        f"Maximum Padding Value: "
        f"{report['maximum_padding_value']:.12f}"
    )

    print(
        f"Rejected Invalid Configurations: "
        f"{report['rejected_invalid_configurations']}"
    )

    print("Validation Used for Fitting: False")
    print("Evaluation Partition Used: False")
    print(f"Total Duration: {elapsed:.3f}s")

    if not args.smoke:
        temporary_path = REPORT_PATH.with_suffix(
            ".tmp"
        )

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                report,
                file,
                indent=4,
                allow_nan=False,
            )

        temporary_path.replace(
            REPORT_PATH
        )

        print(f"Verification Report: {REPORT_PATH}")

    else:
        print("Smoke Test: No reports written.")

    print("Normalization Integrity Verification: PASSED")


if __name__ == "__main__":
    main()