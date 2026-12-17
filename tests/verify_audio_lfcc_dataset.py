import csv
import json
import time

from collections import Counter, defaultdict

import numpy as np

from tqdm import tqdm

from ml.audio.config import FEATURE_MANIFESTS

from ml.audio.preprocessing import AudioPreprocessor

from ml.audio_v2.config import (
    ROOT,
    REPORT_DIR,
    LFCC_FEATURE_DIR,
    LFCC_COEFFICIENTS,
    LINEAR_FILTERS,
    SPECTROGRAM_FRAMES,
    NUM_SAMPLES,
    HOP_LENGTH,
    WIN_LENGTH,
    LOG_EPSILON,
    SEED,
)

from ml.audio_v2.lfcc import LFCCExtractor

from ml.audio_v2.extract_features import (
    EXPECTED_COUNTS,
    get_file_hash,
    get_feature_configuration,
    load_waveform,
    prepare_segment,
)


CHUNK_SIZE = 256

SAMPLES_PER_CATEGORY = 2

EXTRACTION_REPORT = (
    REPORT_DIR / "lfcc_extraction_all.json"
)

VERIFICATION_REPORT = (
    REPORT_DIR / "lfcc_integrity_verification.json"
)

EXPECTED_CLASS_COUNTS = {
    "train": {
        0: 3240,
        1: 30796,
    },
    "dev": {
        0: 3381,
        1: 30666,
    },
}


def read_manifest(path):
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def load_extraction_report():
    with EXTRACTION_REPORT.open(
        "r",
        encoding="utf-8",
    ) as file:
        report = json.load(file)

    if report["mode"] != "full":
        raise RuntimeError(
            "Expected a full extraction report."
        )

    if report["evaluation_partition_used"] is not False:
        raise RuntimeError(
            "Evaluation partition must remain excluded."
        )

    if (
        report["feature_configuration"]
        != get_feature_configuration()
    ):
        raise RuntimeError(
            "LFCC feature configuration mismatch."
        )

    if set(report["splits"]) != {"train", "dev"}:
        raise RuntimeError(
            "Unexpected extraction partitions."
        )

    return report


def verify_manifest_alignment(split, extraction_report):
    source_path = FEATURE_MANIFESTS[split]

    lfcc_manifest_path = (
        LFCC_FEATURE_DIR
        / split
        / "manifest.csv"
    )

    lfcc_feature_path = (
        LFCC_FEATURE_DIR
        / split
        / "features.npy"
    )

    extraction = extraction_report["splits"][split]

    if (
        get_file_hash(source_path)
        != extraction["source_manifest_sha256"]
    ):
        raise RuntimeError(
            "Source manifest fingerprint mismatch."
        )

    if (
        get_file_hash(lfcc_manifest_path)
        != extraction["manifest_sha256"]
    ):
        raise RuntimeError(
            "LFCC manifest fingerprint mismatch."
        )

    source_records = read_manifest(source_path)

    lfcc_records = read_manifest(lfcc_manifest_path)

    expected = EXPECTED_COUNTS[split]

    if len(source_records) != expected["segments"]:
        raise RuntimeError(
            "Unexpected source segment count."
        )

    if len(lfcc_records) != len(source_records):
        raise RuntimeError(
            "LFCC manifest segment count mismatch."
        )

    expected_feature_path = (
        lfcc_feature_path.relative_to(ROOT).as_posix()
    )

    grouped = defaultdict(list)

    class_counts = Counter()

    for index, (source, lfcc) in enumerate(
        zip(source_records, lfcc_records)
    ):
        for field, value in source.items():
            if field == "feature_path":
                continue

            if lfcc.get(field) != value:
                raise RuntimeError(
                    f"Segment alignment mismatch: "
                    f"{split}, {index}, {field}"
                )

        if int(lfcc["feature_index"]) != index:
            raise RuntimeError(
                "Feature index mismatch."
            )

        if lfcc["split"] != split:
            raise RuntimeError(
                "Incorrect partition identifier."
            )

        if lfcc["feature_path"] != expected_feature_path:
            raise RuntimeError(
                "Incorrect LFCC feature path."
            )

        if lfcc["feature_type"] != "lfcc":
            raise RuntimeError(
                "Incorrect acoustic feature type."
            )

        if int(lfcc["feature_rows"]) != LFCC_COEFFICIENTS:
            raise RuntimeError(
                "Incorrect LFCC coefficient count."
            )

        if int(lfcc["feature_columns"]) != SPECTROGRAM_FRAMES:
            raise RuntimeError(
                "Incorrect LFCC time dimension."
            )

        label = int(lfcc["label"])

        if label not in (0, 1):
            raise RuntimeError(
                "Invalid recording label."
            )

        valid_samples = int(lfcc["valid_samples"])

        padded_samples = int(lfcc["padded_samples"])

        if not 0 < valid_samples <= NUM_SAMPLES:
            raise RuntimeError(
                "Invalid valid sample count."
            )

        if valid_samples + padded_samples != NUM_SAMPLES:
            raise RuntimeError(
                "Invalid segment padding."
            )

        grouped[lfcc["audio_id"]].append(lfcc)

        class_counts[label] += 1

    if len(grouped) != expected["recordings"]:
        raise RuntimeError(
            "Recording count mismatch."
        )

    if dict(class_counts) != EXPECTED_CLASS_COUNTS[split]:
        raise RuntimeError(
            "Segment class distribution mismatch."
        )

    for audio_id, segments in grouped.items():
        segment_count = len(segments)

        indices = [
            int(record["segment_index"])
            for record in segments
        ]

        if indices != list(range(segment_count)):
            raise RuntimeError(
                f"Segment ordering mismatch: {audio_id}"
            )

        for record in segments:
            if (
                int(record["recording_segment_count"])
                != segment_count
            ):
                raise RuntimeError(
                    f"Segment count mismatch: {audio_id}"
                )

        weights = np.asarray(
            [
                float(record["recording_weight"])
                for record in segments
            ],
            dtype=np.float64,
        )

        if not np.allclose(
            weights,
            1.0 / segment_count,
            rtol=0,
            atol=1e-8,
        ):
            raise RuntimeError(
                f"Recording weight mismatch: {audio_id}"
            )

        if not np.isclose(
            weights.sum(),
            1.0,
            rtol=0,
            atol=1e-8,
        ):
            raise RuntimeError(
                f"Total recording weight mismatch: {audio_id}"
            )

    print("Source Manifest Fingerprint: PASSED")
    print("LFCC Manifest Fingerprint: PASSED")
    print("Log-Mel and LFCC Segment Alignment: PASSED")
    print("Recording Weights: PASSED")
    print("Class Distribution: PASSED")

    return source_records, lfcc_records, grouped


def verify_feature_array(
    split,
    records,
    extraction_report,
):
    path = (
        LFCC_FEATURE_DIR
        / split
        / "features.npy"
    )

    features = np.load(
        path,
        mmap_mode="r",
        allow_pickle=False,
    )

    expected_shape = (
        len(records),
        LFCC_COEFFICIENTS,
        SPECTROGRAM_FRAMES,
    )

    if features.shape != expected_shape:
        raise RuntimeError(
            "Unexpected LFCC array shape."
        )

    if features.dtype != np.float32:
        raise RuntimeError(
            "Unexpected LFCC data type."
        )

    minimum_value = float("inf")

    maximum_value = float("-inf")

    constant_segments = 0

    verified_padding_frames = 0

    padding_c0 = float(
        np.sqrt(LINEAR_FILTERS)
        * np.log(LOG_EPSILON)
    )

    frame_centers = (
        np.arange(SPECTROGRAM_FRAMES)
        * HOP_LENGTH
    )

    for start in tqdm(
        range(0, len(features), CHUNK_SIZE),
        desc=f"Verifying {split.upper()} LFCC",
    ):
        end = min(
            start + CHUNK_SIZE,
            len(features),
        )

        chunk = features[start:end]

        if not np.isfinite(chunk).all():
            raise RuntimeError(
                f"Non-finite LFCC values at index {start}."
            )

        minimum_value = min(
            minimum_value,
            float(chunk.min()),
        )

        maximum_value = max(
            maximum_value,
            float(chunk.max()),
        )

        constant_segments += int(
            np.sum(
                np.ptp(
                    chunk,
                    axis=(1, 2),
                ) == 0
            )
        )

        for offset, record in enumerate(
            records[start:end]
        ):
            valid_samples = int(
                record["valid_samples"]
            )

            if valid_samples >= NUM_SAMPLES:
                continue

            padding_mask = (
                frame_centers - WIN_LENGTH // 2
                >= valid_samples
            )

            if not np.any(padding_mask):
                continue

            padded_features = chunk[offset][:, padding_mask]

            if not np.allclose(
                padded_features[0],
                padding_c0,
                rtol=0,
                atol=1e-4,
            ):
                raise RuntimeError(
                    "Unexpected C0 value in fully padded frames."
                )

            if not np.allclose(
                padded_features[1:],
                0.0,
                rtol=0,
                atol=1e-4,
            ):
                raise RuntimeError(
                    "Unexpected higher-order padding coefficients."
                )

            verified_padding_frames += int(
                padding_mask.sum()
            )

    if constant_segments != 0:
        raise RuntimeError(
            "Constant LFCC segments detected."
        )

    extraction = extraction_report["splits"][split]

    if not np.isclose(
        minimum_value,
        extraction["minimum_feature_value"],
        rtol=0,
        atol=1e-6,
    ):
        raise RuntimeError(
            "Minimum feature value mismatch."
        )

    if not np.isclose(
        maximum_value,
        extraction["maximum_feature_value"],
        rtol=0,
        atol=1e-6,
    ):
        raise RuntimeError(
            "Maximum feature value mismatch."
        )

    if path.stat().st_size != extraction["storage_bytes"]:
        raise RuntimeError(
            "Feature storage size mismatch."
        )

    print(f"Feature Array Shape: {features.shape}")
    print(f"Feature Data Type: {features.dtype}")
    print(f"Minimum Feature Value: {minimum_value:.6f}")
    print(f"Maximum Feature Value: {maximum_value:.6f}")
    print(f"Constant Segments: {constant_segments}")

    print(
        f"Verified Fully Padded Frames: "
        f"{verified_padding_frames}"
    )

    print("Full Numerical Integrity: PASSED")
    print("Padding Coefficient Verification: PASSED")

    return features, {
        "shape": list(features.shape),
        "dtype": str(features.dtype),
        "minimum_feature_value": minimum_value,
        "maximum_feature_value": maximum_value,
        "constant_segments": constant_segments,
        "verified_padding_frames": verified_padding_frames,
        "storage_bytes": path.stat().st_size,
    }


def select_recordings(grouped):
    categories = defaultdict(list)

    for audio_id, records in grouped.items():
        attack = records[0]["attack_id"]

        categories[attack].append(audio_id)

    if len(categories) != 7:
        raise RuntimeError(
            "Expected seven recording categories."
        )

    generator = np.random.default_rng(SEED)

    selected = []

    for attack in sorted(categories):
        audio_ids = sorted(
            categories[attack]
        )

        indices = generator.choice(
            len(audio_ids),
            size=SAMPLES_PER_CATEGORY,
            replace=False,
        )

        selected.extend(
            audio_ids[int(index)]
            for index in indices
        )

    return selected


def verify_feature_regeneration(
    source_records,
    grouped,
    lfcc_features,
):
    extractor = LFCCExtractor()

    preprocessor = AudioPreprocessor()

    log_mel_path = (
        ROOT / source_records[0]["feature_path"]
    )

    log_mel_features = np.load(
        log_mel_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    if len(log_mel_features) != len(source_records):
        raise RuntimeError(
            "Log-Mel feature count mismatch."
        )

    selected = select_recordings(grouped)

    verified_segments = 0

    maximum_lfcc_difference = 0.0

    maximum_log_mel_difference = 0.0

    for audio_id in tqdm(
        selected,
        desc="Regenerating Features",
    ):
        segments = grouped[audio_id]

        waveform = load_waveform(
            segments[0]
        )

        for record in segments:
            index = int(
                record["feature_index"]
            )

            waveform_segment = prepare_segment(
                waveform,
                record,
            )

            regenerated_lfcc = extractor.extract(
                waveform_segment
            )

            regenerated_log_mel = (
                preprocessor.extract_log_mel(
                    waveform_segment
                )
            )

            stored_lfcc = lfcc_features[index]

            stored_log_mel = log_mel_features[index]

            lfcc_difference = float(
                np.max(
                    np.abs(
                        regenerated_lfcc - stored_lfcc
                    )
                )
            )

            log_mel_difference = float(
                np.max(
                    np.abs(
                        regenerated_log_mel - stored_log_mel
                    )
                )
            )

            maximum_lfcc_difference = max(
                maximum_lfcc_difference,
                lfcc_difference,
            )

            maximum_log_mel_difference = max(
                maximum_log_mel_difference,
                log_mel_difference,
            )

            if not np.allclose(
                regenerated_lfcc,
                stored_lfcc,
                rtol=1e-5,
                atol=1e-5,
            ):
                raise RuntimeError(
                    f"LFCC regeneration mismatch: {audio_id}"
                )

            if not np.allclose(
                regenerated_log_mel,
                stored_log_mel,
                rtol=1e-5,
                atol=1e-5,
            ):
                raise RuntimeError(
                    f"Log-Mel regeneration mismatch: {audio_id}"
                )

            verified_segments += 1

    print(f"Regenerated Recordings: {len(selected)}")
    print(f"Regenerated Segments: {verified_segments}")

    print(
        f"Maximum LFCC Difference: "
        f"{maximum_lfcc_difference:.10f}"
    )

    print(
        f"Maximum Log-Mel Difference: "
        f"{maximum_log_mel_difference:.10f}"
    )

    print("Independent Feature Regeneration: PASSED")

    return {
        "verified_recordings": len(selected),
        "verified_segments": verified_segments,
        "maximum_lfcc_difference": maximum_lfcc_difference,
        "maximum_log_mel_difference": maximum_log_mel_difference,
        "selected_audio_ids": selected,
    }


def verify_partition_separation(
    train_records,
    dev_records,
):
    results = {}

    for field in (
        "audio_id",
        "speaker_id",
        "audio_sha256",
    ):
        train_values = {
            record[field]
            for record in train_records
        }

        dev_values = {
            record[field]
            for record in dev_records
        }

        overlap = train_values & dev_values

        if overlap:
            raise RuntimeError(
                f"Cross-partition overlap: {field}"
            )

        results[field] = {
            "train_unique": len(train_values),
            "dev_unique": len(dev_values),
            "overlap": len(overlap),
        }

        print(
            f"{field}: "
            f"Train={len(train_values)}, "
            f"Dev={len(dev_values)}, "
            f"Overlap={len(overlap)}"
        )

    print("Cross-Partition Separation: PASSED")

    return results


def main():
    start_time = time.perf_counter()

    extraction_report = load_extraction_report()

    print("DeepTrace AI - LFCC Dataset Integrity Verification")
    print("=" * 78)
    print("Partitions: Training and Development")
    print("Evaluation Partition: Excluded")
    print(f"Verification Chunk Size: {CHUNK_SIZE}")

    print(
        f"Regeneration Samples Per Category: "
        f"{SAMPLES_PER_CATEGORY}"
    )

    split_results = {}

    partition_records = {}

    for split in ("train", "dev"):
        print("=" * 78)
        print(f"Partition: {split.upper()}")
        print("=" * 78)

        (
            source_records,
            lfcc_records,
            grouped,
        ) = verify_manifest_alignment(
            split,
            extraction_report,
        )

        features, array_results = verify_feature_array(
            split,
            lfcc_records,
            extraction_report,
        )

        regeneration_results = (
            verify_feature_regeneration(
                source_records,
                grouped,
                features,
            )
        )

        partition_records[split] = lfcc_records

        split_results[split] = {
            "recordings": len(grouped),
            "segments": len(lfcc_records),
            "array_verification": array_results,
            "feature_regeneration": regeneration_results,
        }

        del features

    print("=" * 78)

    separation_results = verify_partition_separation(
        partition_records["train"],
        partition_records["dev"],
    )

    total_recordings = sum(
        result["recordings"]
        for result in split_results.values()
    )

    total_segments = sum(
        result["segments"]
        for result in split_results.values()
    )

    regenerated_recordings = sum(
        result["feature_regeneration"]["verified_recordings"]
        for result in split_results.values()
    )

    regenerated_segments = sum(
        result["feature_regeneration"]["verified_segments"]
        for result in split_results.values()
    )

    elapsed = time.perf_counter() - start_time

    report = {
        "feature_configuration": get_feature_configuration(),
        "evaluation_partition_used": False,
        "verified_recordings": total_recordings,
        "verified_segments": total_segments,
        "regenerated_recordings": regenerated_recordings,
        "regenerated_segments": regenerated_segments,
        "verification_seconds": elapsed,
        "partition_separation": separation_results,
        "splits": split_results,
        "verification_status": "passed",
    }

    temporary_path = VERIFICATION_REPORT.with_suffix(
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
        VERIFICATION_REPORT
    )

    print("=" * 78)
    print("LFCC Dataset Integrity Summary")
    print("=" * 78)
    print(f"Verified Recordings: {total_recordings}")
    print(f"Verified LFCC Features: {total_segments}")
    print(f"Regenerated Recordings: {regenerated_recordings}")
    print(f"Regenerated Segments: {regenerated_segments}")
    print("Evaluation Partition Used: False")
    print(f"Total Verification Duration: {elapsed:.3f}s")
    print(f"Verification Report: {VERIFICATION_REPORT}")
    print("LFCC Dataset Integrity Verification: PASSED")


if __name__ == "__main__":
    main()