import csv
import hashlib
import json
import time

from collections import Counter, defaultdict

import numpy as np

from tqdm import tqdm

from ml.audio.config import FEATURE_MANIFESTS

from ml.audio_v2.config import (
    ROOT,
    REPORT_DIR,
    LFCC_FEATURE_DIR,
    NUM_SAMPLES,
    LFCC_COEFFICIENTS,
    SPECTROGRAM_FRAMES,
    SEED,
)

from ml.audio_v2.extract_features import (
    load_manifest,
    load_waveform,
    prepare_segment,
    get_feature_configuration,
)

from ml.audio_v2.lfcc import LFCCExtractor

from ml.audio_v2.normalization import (
    FoldAudioNormalizer,
    get_valid_frame_count,
)


EXPECTED_RECORDINGS = 71237
EXPECTED_SEGMENTS = 91386
EXPECTED_BONAFIDE_RECORDINGS = 7355
EXPECTED_SPOOF_RECORDINGS = 63882
EXPECTED_BONAFIDE_SEGMENTS = 9284
EXPECTED_SPOOF_SEGMENTS = 82102
CHUNK_SIZE = 256

EXPECTED_ATTACKS = {
    f"A{index:02d}"
    for index in range(7, 20)
}


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def read_manifest(path):
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    started = time.perf_counter()

    evaluation_dir = LFCC_FEATURE_DIR / "eval"

    feature_path = evaluation_dir / "features.npy"
    manifest_path = evaluation_dir / "manifest.csv"

    extraction_path = (
        REPORT_DIR / "lfcc_extraction_eval.json"
    )

    calibration_dir = REPORT_DIR / "calibration"

    threshold_path = (
        calibration_dir / "threshold_config.json"
    )

    verification_path = (
        calibration_dir / "threshold_verification.json"
    )

    extraction = json.loads(
        extraction_path.read_text()
    )

    threshold = json.loads(
        threshold_path.read_text()
    )

    verification = json.loads(
        verification_path.read_text()
    )

    require(
        threshold["threshold_frozen"],
        "Decision threshold is not frozen.",
    )

    require(
        not threshold["evaluation_partition_used"],
        "Invalid calibration provenance.",
    )

    require(
        verification["verification_status"] == "passed",
        "Threshold verification is unavailable.",
    )

    require(
        file_hash(threshold_path)
        == verification["threshold_config_sha256"],
        "Frozen threshold fingerprint mismatch.",
    )

    checkpoint_path = ROOT / threshold["checkpoint_path"]

    normalization_path = (
        ROOT / threshold["normalization_path"]
    )

    require(
        file_hash(checkpoint_path)
        == threshold["checkpoint_sha256"],
        "Model checkpoint fingerprint mismatch.",
    )

    require(
        file_hash(normalization_path)
        == threshold["normalization_sha256"],
        "Normalization fingerprint mismatch.",
    )

    require(
        extraction["mode"] == "full"
        and extraction["evaluation_partition_used"]
        and set(extraction["splits"]) == {"eval"},
        "Invalid extraction report.",
    )

    require(
        extraction["feature_configuration"]
        == get_feature_configuration(),
        "Feature configuration mismatch.",
    )

    extraction_result = extraction["splits"]["eval"]

    require(
        file_hash(manifest_path)
        == extraction_result["manifest_sha256"],
        "Evaluation manifest fingerprint mismatch.",
    )

    require(
        file_hash(FEATURE_MANIFESTS["eval"])
        == extraction_result["source_manifest_sha256"],
        "Source manifest fingerprint mismatch.",
    )

    require(
        feature_path.stat().st_size
        == extraction_result["storage_bytes"],
        "Feature storage size mismatch.",
    )

    print("Frozen Model Artifacts: VERIFIED")
    print("Extraction Provenance: VERIFIED")

    source_records, source_groups = load_manifest("eval")

    records = read_manifest(manifest_path)

    require(
        len(records) == EXPECTED_SEGMENTS,
        "Unexpected evaluation segment count.",
    )

    require(
        len(source_groups) == EXPECTED_RECORDINGS,
        "Unexpected evaluation recording count.",
    )

    grouped = defaultdict(list)

    segment_counts = Counter()

    relative_feature_path = (
        feature_path.relative_to(ROOT).as_posix()
    )

    for index, (record, source) in enumerate(
        zip(records, source_records, strict=True)
    ):
        require(
            int(record["feature_index"]) == index,
            f"Feature index mismatch: {index}",
        )

        require(
            record["feature_path"] == relative_feature_path,
            "Incorrect feature storage path.",
        )

        require(
            record["feature_type"] == "lfcc",
            "Incorrect feature representation.",
        )

        require(
            int(record["feature_rows"])
            == LFCC_COEFFICIENTS,
            "Incorrect feature row count.",
        )

        require(
            int(record["feature_columns"])
            == SPECTROGRAM_FRAMES,
            "Incorrect feature column count.",
        )

        for field, value in source.items():
            if field != "feature_path":
                require(
                    record[field] == value,
                    f"Source alignment mismatch: {field}",
                )

        valid = int(record["valid_samples"])
        padded = int(record["padded_samples"])

        require(
            0 < valid <= NUM_SAMPLES
            and padded >= 0
            and valid + padded == NUM_SAMPLES,
            "Invalid segment padding.",
        )

        grouped[record["audio_id"]].append(record)

        segment_counts[int(record["label"])] += 1

    require(
        len(grouped) == EXPECTED_RECORDINGS,
        "Recording grouping mismatch.",
    )

    recording_counts = Counter()
    attack_counts = Counter()

    for segments in grouped.values():
        first = segments[0]

        label = int(first["label"])
        attack = first["attack_id"]

        require(
            (label == 0 and attack == "-")
            or (label == 1 and attack in EXPECTED_ATTACKS),
            "Invalid attack and label combination.",
        )

        recording_counts[label] += 1

        attack_counts[attack] += 1

        require(
            np.isclose(
                sum(
                    float(item["recording_weight"])
                    for item in segments
                ),
                1.0,
                rtol=0,
                atol=1e-8,
            ),
            "Invalid recording weights.",
        )

    require(
        recording_counts
        == {
            0: EXPECTED_BONAFIDE_RECORDINGS,
            1: EXPECTED_SPOOF_RECORDINGS,
        },
        "Recording class counts mismatch.",
    )

    require(
        segment_counts
        == {
            0: EXPECTED_BONAFIDE_SEGMENTS,
            1: EXPECTED_SPOOF_SEGMENTS,
        },
        "Segment class counts mismatch.",
    )

    for attack in EXPECTED_ATTACKS:
        require(
            attack_counts[attack] == 4914,
            f"Unexpected recording count: {attack}",
        )

    print("Manifest Alignment: VERIFIED")
    print("Recording Weights: VERIFIED")
    print("Class and Attack Distribution: VERIFIED")

    separation = {}

    for split in ("train", "dev"):
        development_records = read_manifest(
            LFCC_FEATURE_DIR / split / "manifest.csv"
        )

        separation[split] = {}

        for field in (
            "audio_id",
            "speaker_id",
            "audio_sha256",
        ):
            evaluation_values = {
                record[field]
                for record in records
            }

            development_values = {
                record[field]
                for record in development_records
            }

            overlap = len(
                evaluation_values & development_values
            )

            require(
                overlap == 0,
                f"Partition overlap: {split}, {field}",
            )

            separation[split][field] = overlap

        development_attacks = {
            record["attack_id"]
            for record in development_records
            if int(record["label"]) == 1
        }

        overlap = len(
            EXPECTED_ATTACKS & development_attacks
        )

        require(
            overlap == 0,
            f"Attack overlap: {split}",
        )

        separation[split]["spoof_attacks"] = overlap

    print("Partition Separation: VERIFIED")

    features = np.load(
        feature_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    expected_shape = (
        EXPECTED_SEGMENTS,
        LFCC_COEFFICIENTS,
        SPECTROGRAM_FRAMES,
    )

    require(
        features.shape == expected_shape,
        "Unexpected feature array shape.",
    )

    require(
        features.dtype == np.float32,
        "Unexpected feature data type.",
    )

    minimum_value = float("inf")
    maximum_value = float("-inf")

    for start in tqdm(
        range(0, len(features), CHUNK_SIZE),
        desc="Verifying LFCC array",
    ):
        chunk = features[start:start + CHUNK_SIZE]

        require(
            np.isfinite(chunk).all(),
            f"Non-finite feature values at {start}.",
        )

        require(
            np.all(
                np.ptp(chunk, axis=(1, 2)) > 0
            ),
            f"Constant feature segment at {start}.",
        )

        minimum_value = min(
            minimum_value,
            float(chunk.min()),
        )

        maximum_value = max(
            maximum_value,
            float(chunk.max()),
        )

    require(
        minimum_value
        == extraction_result["minimum_feature_value"],
        "Minimum feature value mismatch.",
    )

    require(
        maximum_value
        == extraction_result["maximum_feature_value"],
        "Maximum feature value mismatch.",
    )

    print("Complete Feature Array: VERIFIED")

    normalization = json.loads(
        normalization_path.read_text()
    )

    fold_config = json.loads(
        (
            REPORT_DIR
            / "folds/full/fold_config.json"
        ).read_text()
    )

    normalizer = FoldAudioNormalizer(
        normalization_path,
        "lfcc",
        "full",
        fold_config["training_manifest"]["sha256"],
    )

    require(
        normalizer.configuration == normalization,
        "Frozen normalization configuration mismatch.",
    )

    extractor = LFCCExtractor()

    generator = np.random.default_rng(SEED)

    category_groups = defaultdict(list)

    for audio_id, segments in grouped.items():
        category_groups[
            segments[0]["attack_id"]
        ].append(audio_id)

    maximum_feature_difference = 0.0
    maximum_padding_value = 0.0

    verified_recordings = 0
    verified_segments = 0

    for attack, audio_ids in sorted(
        category_groups.items()
    ):
        selected = generator.choice(
            audio_ids,
            size=2,
            replace=False,
        )

        for audio_id in selected:
            segments = grouped[str(audio_id)]

            waveform = load_waveform(segments[0])

            for record in segments:
                index = int(record["feature_index"])

                segment = prepare_segment(
                    waveform,
                    record,
                )

                regenerated = extractor.extract(
                    segment
                )

                difference = float(
                    np.max(
                        np.abs(
                            regenerated - features[index]
                        )
                    )
                )

                require(
                    difference <= 1e-5,
                    f"LFCC regeneration mismatch: {index}",
                )

                maximum_feature_difference = max(
                    maximum_feature_difference,
                    difference,
                )

                valid_samples = int(
                    record["valid_samples"]
                )

                normalized, mask = normalizer.normalize(
                    features[index],
                    valid_samples,
                )

                require(
                    normalized.shape
                    == expected_shape[1:],
                    "Normalized feature shape mismatch.",
                )

                require(
                    normalized.dtype == np.float32
                    and np.isfinite(normalized).all(),
                    "Invalid normalized features.",
                )

                require(
                    mask.shape == (SPECTROGRAM_FRAMES,)
                    and mask.dtype == np.bool_,
                    "Invalid frame mask.",
                )

                expected_mask = (
                    np.arange(SPECTROGRAM_FRAMES)
                    < get_valid_frame_count(valid_samples)
                )

                require(
                    np.array_equal(mask, expected_mask),
                    "Valid frame mask mismatch.",
                )

                if np.any(~mask):
                    padding_value = float(
                        np.max(
                            np.abs(normalized[:, ~mask])
                        )
                    )

                    maximum_padding_value = max(
                        maximum_padding_value,
                        padding_value,
                    )

                    require(
                        padding_value == 0.0,
                        "Nonzero normalized padding.",
                    )

                verified_segments += 1

            verified_recordings += 1

    require(
        verified_recordings == 28,
        "Incomplete category verification.",
    )

    report = {
        "partition": "eval",
        "recordings": len(grouped),
        "segments": len(records),
        "feature_array_shape": list(features.shape),
        "feature_dtype": str(features.dtype),
        "recording_class_counts": dict(recording_counts),
        "segment_class_counts": dict(segment_counts),
        "attack_recording_counts": dict(attack_counts),
        "partition_separation": separation,
        "minimum_feature_value": minimum_value,
        "maximum_feature_value": maximum_value,
        "regenerated_recordings": verified_recordings,
        "regenerated_segments": verified_segments,
        "maximum_feature_difference": maximum_feature_difference,
        "maximum_normalized_padding_value": maximum_padding_value,
        "feature_manifest_sha256": file_hash(manifest_path),
        "checkpoint_sha256": file_hash(checkpoint_path),
        "normalization_sha256": file_hash(normalization_path),
        "threshold_config_sha256": file_hash(threshold_path),
        "threshold_frozen": True,
        "normalization_refitted": False,
        "model_predictions_generated": False,
        "evaluation_partition_used": True,
        "verification_duration_seconds": (
            time.perf_counter() - started
        ),
        "verification_status": "passed",
    }

    output = (
        REPORT_DIR
        / "evaluation_feature_integrity_verification.json"
    )

    output.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False,
        )
    )

    print("=" * 76)
    print("DeepTrace AI - Evaluation LFCC Integrity Verification")
    print("=" * 76)
    print(f"Verified Recordings: {len(grouped):,}")
    print(f"Verified Features: {len(records):,}")
    print(f"Feature Array Shape: {features.shape}")
    print(f"Bonafide Recordings: {recording_counts[0]:,}")
    print(f"Spoof Recordings: {recording_counts[1]:,}")
    print(f"Unseen Attack Types: {len(EXPECTED_ATTACKS)}")
    print(f"Partition Separation: {separation}")
    print(f"Regenerated Recordings: {verified_recordings}")
    print(f"Regenerated Features: {verified_segments}")
    print(
        f"Maximum Feature Difference: "
        f"{maximum_feature_difference:.12f}"
    )
    print(
        f"Maximum Normalized Padding Value: "
        f"{maximum_padding_value:.12f}"
    )
    print("Frozen Model Artifacts: VERIFIED")
    print("Normalization Refitted: False")
    print("Model Predictions Generated: False")
    print(
        f"Duration: "
        f"{report['verification_duration_seconds']:.3f}s"
    )
    print(f"Report: {output}")
    print("Evaluation Feature Integrity: PASSED")


if __name__ == "__main__":
    main()
