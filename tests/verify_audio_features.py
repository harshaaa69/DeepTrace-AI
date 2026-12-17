import csv
import json
import time

from collections import Counter
from itertools import combinations, groupby

import numpy as np

from tqdm import tqdm

from ml.audio.config import (
    ROOT,
    AUDIO_MANIFESTS,
    MANIFEST_DIR,
    FEATURE_DIR,
    REPORT_DIR,
    SAMPLE_RATE,
    NUM_SAMPLES,
    STRIDE_SAMPLES,
    N_MELS,
    SPECTROGRAM_FRAMES,
    LOG_EPSILON,
    SEED,
)

from ml.audio.preprocessing import AudioPreprocessor


SPLITS = ("train", "dev", "eval")

EXPECTED_SEGMENTS = {
    "train": 34036,
    "dev": 34047,
    "eval": 91386,
}

CHUNK_SIZE = 256


def load_csv(path):
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def expected_segment_starts(num_samples):
    if num_samples <= NUM_SAMPLES:
        return [0]

    final_start = num_samples - NUM_SAMPLES

    starts = list(
        range(
            0,
            final_start + 1,
            STRIDE_SAMPLES,
        )
    )

    if starts[-1] != final_start:
        starts.append(final_start)

    return starts


def verify_feature_array(array, split):
    expected_shape = (
        EXPECTED_SEGMENTS[split],
        N_MELS,
        SPECTROGRAM_FRAMES,
    )

    require(
        array.shape == expected_shape,
        f"Unexpected array shape in {split}.",
    )

    require(
        array.dtype == np.float32,
        f"Unexpected feature dtype in {split}.",
    )

    minimum = float("inf")
    maximum = float("-inf")
    uniform_features = 0

    floor = float(np.log(LOG_EPSILON))

    for start in tqdm(
        range(0, len(array), CHUNK_SIZE),
        desc=f"Checking {split.upper()} Arrays",
    ):
        block = array[
            start:start + CHUNK_SIZE
        ]

        require(
            np.isfinite(block).all(),
            f"Non-finite values at feature index {start}.",
        )

        block_minimum = float(block.min())
        block_maximum = float(block.max())

        require(
            block_minimum >= floor - 1e-5,
            f"Feature value below Log-Mel floor in {split}.",
        )

        minimum = min(
            minimum,
            block_minimum,
        )

        maximum = max(
            maximum,
            block_maximum,
        )

        ranges = np.ptp(
            block,
            axis=(1, 2),
        )

        uniform_features += int(
            np.sum(ranges <= 1e-8)
        )

    return {
        "minimum": minimum,
        "maximum": maximum,
        "uniform_features": uniform_features,
    }


def verify_recording_group(
    audio_id,
    rows,
    source,
    split,
    feature_path,
):
    num_samples = int(
        source["num_samples"]
    )

    expected_starts = expected_segment_starts(
        num_samples
    )

    segment_count = len(rows)

    require(
        segment_count == len(expected_starts),
        f"Segment count mismatch: {audio_id}",
    )

    total_weight = 0.0
    previous_end = 0

    for index, row in enumerate(rows):
        start = int(row["start_sample"])
        end = int(row["end_sample"])

        valid = int(row["valid_samples"])
        padding = int(row["padded_samples"])

        require(
            row["split"] == split,
            f"Split mismatch: {audio_id}",
        )

        require(
            row["feature_path"] == feature_path,
            f"Feature path mismatch: {audio_id}",
        )

        require(
            row["audio_path"] == source["path"],
            f"Audio path mismatch: {audio_id}",
        )

        for field in (
            "audio_id",
            "speaker_id",
            "attack_id",
            "label",
            "class_name",
            "audio_sha256",
        ):
            require(
                row[field] == source[field],
                f"{field} mismatch: {audio_id}",
            )

        require(
            int(row["recording_samples"]) == num_samples,
            f"Recording length mismatch: {audio_id}",
        )

        require(
            np.isclose(
                float(row["recording_duration_seconds"]),
                num_samples / SAMPLE_RATE,
                rtol=0,
                atol=1e-8,
            ),
            f"Recording duration mismatch: {audio_id}",
        )

        require(
            int(row["recording_segment_count"]) == segment_count,
            f"Recording segment metadata mismatch: {audio_id}",
        )

        require(
            int(row["segment_index"]) == index,
            f"Segment ordering mismatch: {audio_id}",
        )

        require(
            start == expected_starts[index],
            f"Unexpected segment start: {audio_id}",
        )

        require(
            end == min(start + NUM_SAMPLES, num_samples),
            f"Unexpected segment end: {audio_id}",
        )

        require(
            0 <= start < end <= num_samples,
            f"Invalid segment boundaries: {audio_id}",
        )

        require(
            start <= previous_end,
            f"Uncovered waveform region: {audio_id}",
        )

        require(
            valid == end - start,
            f"Valid sample count mismatch: {audio_id}",
        )

        require(
            padding == NUM_SAMPLES - valid,
            f"Padding sample count mismatch: {audio_id}",
        )

        require(
            np.isclose(
                float(row["start_seconds"]),
                start / SAMPLE_RATE,
                rtol=0,
                atol=1e-8,
            ),
            f"Start timestamp mismatch: {audio_id}",
        )

        require(
            np.isclose(
                float(row["end_seconds"]),
                end / SAMPLE_RATE,
                rtol=0,
                atol=1e-8,
            ),
            f"End timestamp mismatch: {audio_id}",
        )

        weight = float(
            row["recording_weight"]
        )

        require(
            np.isclose(
                weight,
                1.0 / segment_count,
                rtol=0,
                atol=1e-8,
            ),
            f"Invalid recording weight: {audio_id}",
        )

        total_weight += weight

        previous_end = end

    require(
        previous_end == num_samples,
        f"Incomplete waveform coverage: {audio_id}",
    )

    require(
        np.isclose(
            total_weight,
            1.0,
            rtol=0,
            atol=1e-8,
        ),
        f"Recording weight sum mismatch: {audio_id}",
    )


def verify_split(split):
    start_time = time.perf_counter()

    source_records = load_csv(
        AUDIO_MANIFESTS[split]
    )

    source_lookup = {
        record["audio_id"]: record
        for record in source_records
    }

    require(
        len(source_lookup) == len(source_records),
        f"Duplicate source IDs in {split}.",
    )

    feature_manifest = (
        MANIFEST_DIR
        / f"audio_features_{split}.csv"
    )

    records = load_csv(
        feature_manifest
    )

    feature_path = (
        FEATURE_DIR
        / split
        / "spectrograms.npy"
    )

    relative_feature_path = (
        feature_path.relative_to(ROOT).as_posix()
    )

    array = np.load(
        feature_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    require(
        len(records) == EXPECTED_SEGMENTS[split],
        f"Manifest row count mismatch: {split}",
    )

    require(
        len(records) == len(array),
        f"Array and manifest count mismatch: {split}",
    )

    print("=" * 72)
    print(f"Split: {split.upper()}")
    print(f"Audio Recordings: {len(source_records)}")
    print(f"Feature Manifest Rows: {len(records)}")
    print(f"Array Shape: {array.shape}")
    print(f"Array Data Type: {array.dtype}")
    print(
        f"Memory-Mapped Array: "
        f"{isinstance(array, np.memmap)}"
    )

    for index, row in enumerate(records):
        require(
            int(row["feature_index"]) == index,
            f"Feature index mismatch at row {index}.",
        )

    array_statistics = verify_feature_array(
        array,
        split,
    )

    seen_audio_ids = set()

    class_recordings = Counter()
    class_segments = Counter()
    attack_recordings = Counter()
    segment_distribution = Counter()

    padded_segments = 0

    total_recording_weight = 0.0

    for audio_id, iterator in tqdm(
        groupby(
            records,
            key=lambda row: row["audio_id"],
        ),
        total=len(source_records),
        desc=f"Checking {split.upper()} Metadata",
    ):
        rows = list(iterator)

        require(
            audio_id not in seen_audio_ids,
            f"Non-contiguous recording group: {audio_id}",
        )

        require(
            audio_id in source_lookup,
            f"Unknown recording ID: {audio_id}",
        )

        source = source_lookup[audio_id]

        verify_recording_group(
            audio_id,
            rows,
            source,
            split,
            relative_feature_path,
        )

        seen_audio_ids.add(audio_id)

        class_recordings[
            source["class_name"]
        ] += 1

        class_segments[
            source["class_name"]
        ] += len(rows)

        attack_recordings[
            source["attack_id"]
        ] += 1

        segment_distribution[
            len(rows)
        ] += 1

        padded_segments += sum(
            int(row["padded_samples"]) > 0
            for row in rows
        )

        total_recording_weight += sum(
            float(row["recording_weight"])
            for row in rows
        )

    require(
        seen_audio_ids == set(source_lookup),
        f"Recording coverage mismatch in {split}.",
    )

    require(
        np.isclose(
            total_recording_weight,
            len(source_records),
            rtol=0,
            atol=1e-6,
        ),
        f"Total recording weight mismatch in {split}.",
    )

    elapsed = time.perf_counter() - start_time

    result = {
        "recordings": len(source_records),
        "spectrograms": len(records),
        "array_shape": list(array.shape),
        "dtype": str(array.dtype),
        "class_recordings": dict(class_recordings),
        "class_segments": dict(class_segments),
        "attack_recordings": dict(
            sorted(attack_recordings.items())
        ),
        "segment_distribution": dict(
            sorted(segment_distribution.items())
        ),
        "padded_segments": padded_segments,
        "total_recording_weight": total_recording_weight,
        "minimum_feature_value": array_statistics["minimum"],
        "maximum_feature_value": array_statistics["maximum"],
        "uniform_features": array_statistics["uniform_features"],
        "verification_seconds": elapsed,
    }

    print("=" * 72)
    print(f"Verified Recordings: {len(seen_audio_ids)}")
    print(f"Verified Spectrograms: {len(records)}")
    print(f"Class Recordings: {dict(class_recordings)}")
    print(f"Class Segments: {dict(class_segments)}")
    print(f"Padded Segments: {padded_segments}")

    print(
        f"Total Recording Weight: "
        f"{total_recording_weight:.6f}"
    )

    print(
        f"Minimum Feature Value: "
        f"{array_statistics['minimum']:.6f}"
    )

    print(
        f"Maximum Feature Value: "
        f"{array_statistics['maximum']:.6f}"
    )

    print(
        f"Uniform Spectrograms: "
        f"{array_statistics['uniform_features']}"
    )

    print("Feature Index Verification: PASSED")
    print("Segment Boundary Verification: PASSED")
    print("Full Recording Coverage: PASSED")
    print("Recording Weight Verification: PASSED")
    print("Original Manifest Consistency: PASSED")
    print(f"Verification Duration: {elapsed:.3f}s")
    print(f"{split.upper()} Feature Integrity: PASSED")

    del array

    return {
        "statistics": result,
        "audio_ids": seen_audio_ids,
        "speaker_ids": {
            record["speaker_id"]
            for record in source_records
        },
        "audio_hashes": {
            record["audio_sha256"]
            for record in source_records
        },
    }


def verify_cross_split_consistency(results):
    print("=" * 72)
    print("Cross-Split Feature Consistency")
    print("=" * 72)

    overlaps = {}

    for first, second in combinations(
        SPLITS,
        2,
    ):
        pair = f"{first}_{second}"

        overlaps[pair] = {}

        for key, title in (
            ("audio_ids", "Audio ID"),
            ("speaker_ids", "Speaker ID"),
            ("audio_hashes", "Waveform Hash"),
        ):
            overlap = (
                results[first][key]
                & results[second][key]
            )

            overlaps[pair][key] = len(overlap)

            print(
                f"{first.upper()} / {second.upper()} "
                f"{title} Overlap: {len(overlap)}"
            )

            require(
                len(overlap) == 0,
                f"Cross-split {title} overlap: {pair}",
            )

    return overlaps


def verify_reproducibility():
    print("=" * 72)
    print("Training Feature Reproducibility")
    print("=" * 72)

    source_records = load_csv(
        AUDIO_MANIFESTS["train"]
    )

    source_lookup = {
        record["audio_id"]: record
        for record in source_records
    }

    feature_records = load_csv(
        MANIFEST_DIR
        / "audio_features_train.csv"
    )

    grouped_features = {
        audio_id: list(iterator)
        for audio_id, iterator in groupby(
            feature_records,
            key=lambda row: row["audio_id"],
        )
    }

    selected_categories = {}

    for record in source_records:
        category = record["attack_id"]

        if category not in selected_categories:
            selected_categories[category] = record["audio_id"]

    require(
        len(selected_categories) == 7,
        "Expected seven training categories.",
    )

    selected_ids = set(
        selected_categories.values()
    )

    remaining_ids = sorted(
        set(source_lookup) - selected_ids
    )

    generator = np.random.default_rng(
        SEED
    )

    random_ids = generator.choice(
        remaining_ids,
        size=13,
        replace=False,
    ).tolist()

    selected_ids.update(random_ids)

    preprocessor = AudioPreprocessor()

    array = np.load(
        FEATURE_DIR / "train" / "spectrograms.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    maximum_difference = 0.0

    verified_segments = 0

    for audio_id in sorted(selected_ids):
        source = source_lookup[audio_id]

        rows = grouped_features[audio_id]

        regenerated = preprocessor.process(
            ROOT / source["path"]
        )

        require(
            regenerated["segment_count"] == len(rows),
            f"Reproducibility segment count mismatch: {audio_id}",
        )

        recording_difference = 0.0

        for segment, row in zip(
            regenerated["segments"],
            rows,
        ):
            require(
                segment["start_sample"] == int(row["start_sample"])
                and segment["end_sample"] == int(row["end_sample"]),
                f"Reproducibility boundary mismatch: {audio_id}",
            )

            saved_feature = array[
                int(row["feature_index"])
            ]

            new_feature = segment[
                "spectrogram"
            ]

            difference = float(
                np.max(
                    np.abs(
                        saved_feature - new_feature
                    )
                )
            )

            require(
                np.allclose(
                    saved_feature,
                    new_feature,
                    rtol=1e-4,
                    atol=1e-5,
                ),
                f"Feature reproducibility failed: {audio_id}",
            )

            recording_difference = max(
                recording_difference,
                difference,
            )

            maximum_difference = max(
                maximum_difference,
                difference,
            )

            verified_segments += 1

        print(
            f"{audio_id} "
            f"| Attack: {source['attack_id']} "
            f"| Segments: {len(rows)} "
            f"| Maximum Difference: "
            f"{recording_difference:.8f} "
            f"| PASSED"
        )

    del array

    print("=" * 72)
    print(f"Regenerated Recordings: {len(selected_ids)}")
    print(f"Regenerated Spectrograms: {verified_segments}")
    print(f"Maximum Feature Difference: {maximum_difference:.8f}")
    print("Feature Reproducibility: PASSED")

    return {
        "split": "train",
        "verified_recordings": len(selected_ids),
        "verified_spectrograms": verified_segments,
        "maximum_absolute_difference": maximum_difference,
        "seed": SEED,
    }


def main():
    start_time = time.perf_counter()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("DeepTrace AI - Audio Feature Integrity Verification")
    print("=" * 72)

    print("Dataset: ASVspoof 2019 Logical Access")
    print("Feature Type: Log-Mel Spectrogram")
    print("Storage Method: NumPy Memory Mapping")
    print(f"Spectrogram Shape: ({N_MELS}, {SPECTROGRAM_FRAMES})")
    print("Feature Data Type: Float32")

    results = {}

    for split in SPLITS:
        results[split] = verify_split(
            split
        )

    overlaps = verify_cross_split_consistency(
        results
    )

    reproducibility = verify_reproducibility()

    total_recordings = sum(
        result["statistics"]["recordings"]
        for result in results.values()
    )

    total_features = sum(
        result["statistics"]["spectrograms"]
        for result in results.values()
    )

    total_uniform_features = sum(
        result["statistics"]["uniform_features"]
        for result in results.values()
    )

    require(
        total_recordings == 121461,
        "Unexpected total recording count.",
    )

    require(
        total_features == 159469,
        "Unexpected total feature count.",
    )

    elapsed = time.perf_counter() - start_time

    report = {
        "dataset": "ASVspoof 2019 LA",
        "total_verified_recordings": total_recordings,
        "total_verified_spectrograms": total_features,
        "total_uniform_features": total_uniform_features,
        "verification_errors": 0,
        "cross_split_overlap": overlaps,
        "reproducibility": reproducibility,
        "verification_seconds": elapsed,
        "splits": {
            split: result["statistics"]
            for split, result in results.items()
        },
    }

    report_path = (
        REPORT_DIR
        / "feature_integrity_verification.json"
    )

    temporary_path = report_path.with_suffix(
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

    temporary_path.replace(report_path)

    print("=" * 72)
    print("Audio Feature Integrity Verification Summary")
    print("=" * 72)
    print(f"Verified Recordings: {total_recordings}")
    print(f"Verified Spectrograms: {total_features}")
    print(f"Uniform Spectrograms: {total_uniform_features}")
    print("Cross-Split Overlap: 0")
    print("Verification Errors: 0")
    print(f"Total Verification Duration: {elapsed:.3f}s")
    print(f"Verification Report: {report_path}")
    print("Audio Feature Integrity Verification: PASSED")


if __name__ == "__main__":
    main()