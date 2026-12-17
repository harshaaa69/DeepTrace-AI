import csv
import hashlib
from collections import Counter
from itertools import combinations

import numpy as np

from tqdm import tqdm

from ml.video.config import (
    ROOT,
    MANIFEST_DIR,
    SEQUENCE_MANIFESTS,
    FEATURE_DIR,
    IMAGE_MODEL_PATH,
    SEQUENCE_LENGTH,
    FEATURE_DIM,
)

from ml.video.spatial_encoder import VideoSpatialEncoder


SPLITS = ("train", "val", "test")

CATEGORIES = (
    "Original",
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
)

EXPECTED_COUNTS = {
    "train": 700,
    "val": 150,
    "test": 150,
}


def load_manifest(path):
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def get_checkpoint_hash():
    with IMAGE_MODEL_PATH.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def verify_feature_file(record, checkpoint_hash):
    path = ROOT / record["path"]

    required_keys = {
        "features",
        "frame_fake_scores",
        "frame_indices",
        "timestamps",
        "bounding_boxes",
        "crop_boxes",
        "detection_scores",
        "fps",
        "total_video_frames",
        "duration_seconds",
        "encoder_checkpoint_epoch",
        "encoder_checkpoint_sha256",
    }

    with np.load(
        path,
        allow_pickle=False,
    ) as data:
        if not required_keys.issubset(data.files):
            raise ValueError(
                "Missing feature metadata."
            )

        features = data["features"]
        scores = data["frame_fake_scores"]
        indices = data["frame_indices"]
        timestamps = data["timestamps"]

        if features.shape != (
            SEQUENCE_LENGTH,
            FEATURE_DIM,
        ):
            raise ValueError(
                f"Invalid feature shape: {features.shape}"
            )

        if features.dtype != np.float32:
            raise ValueError(
                "Features must use float32."
            )

        if not np.isfinite(features).all():
            raise ValueError(
                "Non-finite feature values detected."
            )

        if np.any(
            np.linalg.norm(features, axis=1) <= 0
        ):
            raise ValueError(
                "Zero feature vector detected."
            )

        if scores.shape != (SEQUENCE_LENGTH,):
            raise ValueError(
                "Invalid frame score shape."
            )

        if scores.dtype != np.float32:
            raise ValueError(
                "Frame scores must use float32."
            )

        if not np.isfinite(scores).all():
            raise ValueError(
                "Non-finite frame scores."
            )

        if np.any(scores < 0) or np.any(scores > 1):
            raise ValueError(
                "Frame scores are outside the valid range."
            )

        if indices.shape != (SEQUENCE_LENGTH,):
            raise ValueError(
                "Invalid frame index shape."
            )

        if not np.all(np.diff(indices) > 0):
            raise ValueError(
                "Invalid temporal frame ordering."
            )

        if timestamps.shape != (SEQUENCE_LENGTH,):
            raise ValueError(
                "Invalid timestamp shape."
            )

        if not np.isfinite(timestamps).all():
            raise ValueError(
                "Non-finite timestamps."
            )

        if not np.all(np.diff(timestamps) > 0):
            raise ValueError(
                "Invalid timestamp ordering."
            )

        saved_hash = str(
            data["encoder_checkpoint_sha256"].item()
        )

        if saved_hash != checkpoint_hash:
            raise ValueError(
                "Encoder checkpoint hash mismatch."
            )

        if record["encoder_checkpoint_sha256"] != checkpoint_hash:
            raise ValueError(
                "Manifest encoder hash mismatch."
            )

        saved_epoch = int(
            data["encoder_checkpoint_epoch"].item()
        )

        if saved_epoch != int(
            record["encoder_checkpoint_epoch"]
        ):
            raise ValueError(
                "Encoder checkpoint epoch mismatch."
            )

        sequence_path = ROOT / record["sequence_path"]

        with np.load(
            sequence_path,
            allow_pickle=False,
        ) as sequence:
            metadata_keys = (
                "frame_indices",
                "timestamps",
                "bounding_boxes",
                "crop_boxes",
                "detection_scores",
                "fps",
                "total_video_frames",
                "duration_seconds",
            )

            for key in metadata_keys:
                if not np.array_equal(
                    data[key],
                    sequence[key],
                ):
                    raise ValueError(
                        f"Sequence metadata mismatch: {key}"
                    )

        feature_hash = hashlib.sha256(
            features.tobytes()
        ).hexdigest()

        return feature_hash, saved_epoch


def verify_split(split, checkpoint_hash):
    manifest_path = (
        MANIFEST_DIR / f"video_features_{split}.csv"
    )

    records = load_manifest(manifest_path)

    sequence_records = load_manifest(
        SEQUENCE_MANIFESTS[split]
    )

    sequence_lookup = {
        record["path"]: record
        for record in sequence_records
    }

    errors = []

    feature_paths = set()
    sequence_paths = set()
    feature_hashes = set()
    source_ids = set()
    group_ids = set()
    checkpoint_epochs = set()

    category_counts = Counter()
    label_counts = Counter()

    if len(records) != EXPECTED_COUNTS[split]:
        errors.append(
            "Unexpected feature manifest count."
        )

    for record in tqdm(
        records,
        desc=f"Verifying {split.upper()}",
    ):
        try:
            if record["split"] != split:
                raise ValueError(
                    "Dataset split mismatch."
                )

            category = record["category"]
            label = int(record["label"])

            if category not in CATEGORIES:
                raise ValueError(
                    "Unknown manipulation category."
                )

            expected_label = (
                0 if category == "Original" else 1
            )

            if label != expected_label:
                raise ValueError(
                    "Incorrect class label."
                )

            if int(record["feature_dim"]) != FEATURE_DIM:
                raise ValueError(
                    "Manifest feature dimension mismatch."
                )

            if int(record["sequence_length"]) != SEQUENCE_LENGTH:
                raise ValueError(
                    "Manifest sequence length mismatch."
                )

            if record["path"] in feature_paths:
                raise ValueError(
                    "Duplicate feature file path."
                )

            feature_paths.add(record["path"])

            sequence_path = record["sequence_path"]

            if sequence_path in sequence_paths:
                raise ValueError(
                    "Duplicate source sequence."
                )

            sequence_paths.add(sequence_path)

            original = sequence_lookup.get(
                sequence_path
            )

            if original is None:
                raise ValueError(
                    "Source sequence not found."
                )

            for field in (
                "video_path",
                "label",
                "category",
                "source_ids",
                "group_id",
                "split",
                "sequence_length",
            ):
                if record[field] != original[field]:
                    raise ValueError(
                        f"Manifest metadata mismatch: {field}"
                    )

            feature_hash, epoch = verify_feature_file(
                record,
                checkpoint_hash,
            )

            if feature_hash in feature_hashes:
                raise ValueError(
                    "Duplicate feature sequence."
                )

            feature_hashes.add(feature_hash)
            checkpoint_epochs.add(epoch)

            source_ids.update(
                record["source_ids"].split("|")
            )

            group_ids.add(record["group_id"])

            category_counts[category] += 1
            label_counts[label] += 1

        except (
            ValueError,
            RuntimeError,
            OSError,
            KeyError,
        ) as error:
            errors.append(
                f"{record['path']}: {error}"
            )

    if sequence_paths != set(sequence_lookup):
        errors.append(
            "Feature and sequence manifest coverage mismatch."
        )

    actual_paths = {
        path.relative_to(ROOT).as_posix()
        for path in (
            FEATURE_DIR / split
        ).rglob("*.npz")
    }

    if actual_paths != feature_paths:
        errors.append(
            "Feature files and manifest paths do not match."
        )

    expected_per_category = (
        EXPECTED_COUNTS[split] // len(CATEGORIES)
    )

    for category in CATEGORIES:
        if category_counts[category] != expected_per_category:
            errors.append(
                f"Unexpected category count: {category}"
            )

    if len(checkpoint_epochs) != 1:
        errors.append(
            "Inconsistent encoder checkpoint epochs."
        )

    print("-" * 72)
    print(f"Split: {split.upper()}")
    print(f"Total Sequences: {len(records)}")
    print(f"Real Sequences: {label_counts[0]}")
    print(f"Fake Sequences: {label_counts[1]}")
    print(f"Unique Feature Hashes: {len(feature_hashes)}")
    print(f"Encoder Checkpoint Epochs: {checkpoint_epochs}")
    print(f"Total Feature Vectors: {len(feature_hashes) * SEQUENCE_LENGTH}")
    print(f"Verification Errors: {len(errors)}")

    for error in errors:
        print(f"ERROR: {error}")

    return {
        "records": records,
        "feature_hashes": feature_hashes,
        "source_ids": source_ids,
        "group_ids": group_ids,
        "checkpoint_epochs": checkpoint_epochs,
        "errors": errors,
    }


def verify_reproducibility(records):
    encoder = VideoSpatialEncoder()

    selected = {}

    for record in records:
        category = record["category"]

        if category not in selected:
            selected[category] = record

    print("=" * 72)
    print("Spatial Feature Reproducibility")
    print("=" * 72)

    for category, record in selected.items():
        with np.load(
            ROOT / record["sequence_path"],
            allow_pickle=False,
        ) as sequence:
            frames = sequence["frames"]

        generated = encoder.encode(
            frames,
            batch_size=32,
        )

        with np.load(
            ROOT / record["path"],
            allow_pickle=False,
        ) as saved:
            expected_features = saved["features"]
            expected_scores = saved["frame_fake_scores"]

            feature_difference = float(
                np.max(
                    np.abs(
                        expected_features
                        - generated["features"]
                    )
                )
            )

            score_difference = float(
                np.max(
                    np.abs(
                        expected_scores
                        - generated["frame_fake_scores"]
                    )
                )
            )

            if not np.allclose(
                expected_features,
                generated["features"],
                rtol=1e-3,
                atol=1e-4,
            ):
                raise RuntimeError(
                    f"Feature reproducibility failed: {category}"
                )

            if not np.allclose(
                expected_scores,
                generated["frame_fake_scores"],
                rtol=1e-3,
                atol=1e-4,
            ):
                raise RuntimeError(
                    f"Score reproducibility failed: {category}"
                )

        print(f"Category: {category}")
        print(f"Maximum Feature Difference: {feature_difference:.8f}")
        print(f"Maximum Score Difference: {score_difference:.8f}")
        print("Reproducibility: PASSED")
        print("-" * 72)


def main():
    print("DeepTrace AI - Video Feature Verification")
    print("=" * 72)

    checkpoint_hash = get_checkpoint_hash()

    print(f"Encoder Checkpoint SHA-256: {checkpoint_hash}")

    results = {}

    total_errors = 0

    for split in SPLITS:
        result = verify_split(
            split,
            checkpoint_hash,
        )

        results[split] = result

        total_errors += len(
            result["errors"]
        )

    print("=" * 72)
    print("Cross-Split Leakage Verification")
    print("=" * 72)

    for first, second in combinations(SPLITS, 2):
        for key, description in (
            ("source_ids", "Source ID"),
            ("group_ids", "Source Group"),
            ("feature_hashes", "Feature Hash"),
        ):
            overlap = (
                results[first][key]
                & results[second][key]
            )

            print(
                f"{first.upper()} / {second.upper()} "
                f"{description} Overlap: {len(overlap)}"
            )

            total_errors += len(overlap)

    all_epochs = set()

    for result in results.values():
        all_epochs.update(
            result["checkpoint_epochs"]
        )

    if len(all_epochs) != 1:
        total_errors += 1

    total_sequences = sum(
        len(result["records"])
        for result in results.values()
    )

    print("=" * 72)
    print(f"Total Sequences: {total_sequences}")
    print(f"Total Feature Vectors: {total_sequences * SEQUENCE_LENGTH}")
    print(f"Total Verification Errors: {total_errors}")

    if total_errors > 0:
        raise SystemExit(
            "Video Feature Verification: FAILED"
        )

    verify_reproducibility(
        results["train"]["records"]
    )

    print("=" * 72)
    print("Video Feature Verification: PASSED")


if __name__ == "__main__":
    main()