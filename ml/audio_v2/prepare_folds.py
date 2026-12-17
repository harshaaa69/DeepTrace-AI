import csv
import json
import time

from collections import Counter, defaultdict

import numpy as np

from ml.audio.config import FEATURE_MANIFESTS

from ml.audio_v2.config import (
    ROOT,
    REPORT_DIR,
    LFCC_FEATURE_DIR,
    ATTACKS,
)

from ml.audio_v2.extract_features import get_file_hash


FOLD_DIR = REPORT_DIR / "folds"

INTEGRITY_REPORT = (
    REPORT_DIR / "lfcc_integrity_verification.json"
)

EXPECTED_COUNTS = {
    "train": {
        "recordings": 25380,
        "segments": 34036,
        "bonafide": 2580,
        "spoof": 22800,
    },
    "dev": {
        "recordings": 24844,
        "segments": 34047,
        "bonafide": 2548,
        "spoof": 22296,
    },
}


def read_csv(path):
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def verify_integrity_report():
    with INTEGRITY_REPORT.open(
        "r",
        encoding="utf-8",
    ) as file:
        report = json.load(file)

    if report["verification_status"] != "passed":
        raise RuntimeError(
            "LFCC integrity verification has not passed."
        )

    if report["evaluation_partition_used"] is not False:
        raise RuntimeError(
            "Unexpected evaluation partition usage."
        )

    if report["verified_recordings"] != 50224:
        raise RuntimeError(
            "Unexpected verified recording count."
        )

    if report["verified_segments"] != 68083:
        raise RuntimeError(
            "Unexpected verified segment count."
        )

    print("LFCC Integrity Report: PASSED")


def load_aligned_records(split):
    if split not in ("train", "dev"):
        raise ValueError(
            "Only training and development are permitted."
        )

    mel_path = FEATURE_MANIFESTS[split]

    lfcc_path = (
        LFCC_FEATURE_DIR
        / split
        / "manifest.csv"
    )

    mel_records = read_csv(mel_path)

    lfcc_records = read_csv(lfcc_path)

    expected = EXPECTED_COUNTS[split]

    if len(mel_records) != expected["segments"]:
        raise RuntimeError(
            "Unexpected Log-Mel segment count."
        )

    if len(lfcc_records) != len(mel_records):
        raise RuntimeError(
            "LFCC segment count mismatch."
        )

    combined = []

    grouped = defaultdict(list)

    for index, (mel, lfcc) in enumerate(
        zip(mel_records, lfcc_records)
    ):
        for field, value in mel.items():
            if field == "feature_path":
                continue

            if lfcc.get(field) != value:
                raise RuntimeError(
                    f"Feature alignment mismatch: "
                    f"{split}, {index}, {field}"
                )

        if int(mel["feature_index"]) != index:
            raise RuntimeError(
                "Feature index mismatch."
            )

        if mel["split"] != split:
            raise RuntimeError(
                "Unexpected source partition."
            )

        label = int(mel["label"])

        if label not in (0, 1):
            raise RuntimeError(
                "Invalid recording label."
            )

        attack = mel["attack_id"]

        if label == 0 and attack != "-":
            raise RuntimeError(
                "Invalid bona fide attack identifier."
            )

        if label == 1 and attack not in ATTACKS:
            raise RuntimeError(
                "Unexpected spoof attack."
            )

        record = {
            **mel,
            "log_mel_feature_path": mel["feature_path"],
            "lfcc_feature_path": lfcc["feature_path"],
        }

        record.pop("feature_path")

        combined.append(record)

        grouped[record["audio_id"]].append(record)

    if len(grouped) != expected["recordings"]:
        raise RuntimeError(
            "Unexpected recording count."
        )

    recording_counts = Counter()

    for audio_id, segments in grouped.items():
        first = segments[0]

        recording_counts[
            int(first["label"])
        ] += 1

        segment_count = len(segments)

        for segment in segments:
            for field in (
                "label",
                "attack_id",
                "speaker_id",
                "audio_sha256",
                "audio_path",
            ):
                if segment[field] != first[field]:
                    raise RuntimeError(
                        f"Inconsistent recording metadata: "
                        f"{audio_id}, {field}"
                    )

            if (
                int(segment["recording_segment_count"])
                != segment_count
            ):
                raise RuntimeError(
                    "Incomplete recording segment coverage."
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
                "Recording weight mismatch."
            )

        if not np.isclose(
            weights.sum(),
            1.0,
            rtol=0,
            atol=1e-8,
        ):
            raise RuntimeError(
                "Total recording weight mismatch."
            )

    if dict(recording_counts) != {
        0: expected["bonafide"],
        1: expected["spoof"],
    }:
        raise RuntimeError(
            "Recording class distribution mismatch."
        )

    print(
        f"{split.upper()} Alignment: PASSED "
        f"| Recordings: {len(grouped)} "
        f"| Segments: {len(combined)}"
    )

    return combined


def summarize_records(records):
    recordings = {}

    segment_counts = Counter()

    for record in records:
        audio_id = record["audio_id"]

        label = int(record["label"])

        segment_counts[label] += 1

        if audio_id not in recordings:
            recordings[audio_id] = record

    recording_counts = Counter(
        int(record["label"])
        for record in recordings.values()
    )

    attack_counts = Counter(
        record["attack_id"]
        for record in recordings.values()
        if int(record["label"]) == 1
    )

    speaker_ids = {
        record["speaker_id"]
        for record in recordings.values()
    }

    return {
        "recordings": len(recordings),
        "segments": len(records),
        "bonafide_recordings": recording_counts[0],
        "spoof_recordings": recording_counts[1],
        "bonafide_segments": segment_counts[0],
        "spoof_segments": segment_counts[1],
        "speaker_count": len(speaker_ids),
        "attack_counts": dict(
            sorted(attack_counts.items())
        ),
        "positive_class_weight": (
            recording_counts[0]
            / recording_counts[1]
        ),
    }


def verify_separation(
    training,
    validation,
    held_out_attack,
):
    if any(
        record["split"] != "train"
        for record in training
    ):
        raise RuntimeError(
            "Invalid training source partition."
        )

    if any(
        record["split"] != "dev"
        for record in validation
    ):
        raise RuntimeError(
            "Invalid validation source partition."
        )

    separation = {}

    for field in (
        "audio_id",
        "speaker_id",
        "audio_sha256",
    ):
        train_values = {
            record[field]
            for record in training
        }

        validation_values = {
            record[field]
            for record in validation
        }

        overlap = (
            train_values & validation_values
        )

        if overlap:
            raise RuntimeError(
                f"Fold leakage detected: {field}"
            )

        separation[field] = len(overlap)

    training_attacks = {
        record["attack_id"]
        for record in training
        if int(record["label"]) == 1
    }

    validation_attacks = {
        record["attack_id"]
        for record in validation
        if int(record["label"]) == 1
    }

    if held_out_attack is not None:
        expected_training = (
            set(ATTACKS) - {held_out_attack}
        )

        if training_attacks != expected_training:
            raise RuntimeError(
                "Unexpected training attack set."
            )

        if validation_attacks != {held_out_attack}:
            raise RuntimeError(
                "Unexpected held-out attack set."
            )

        if training_attacks & validation_attacks:
            raise RuntimeError(
                "Spoof attack leakage detected."
            )

    else:
        if training_attacks != set(ATTACKS):
            raise RuntimeError(
                "Incomplete full training attack set."
            )

        if validation_attacks != set(ATTACKS):
            raise RuntimeError(
                "Incomplete full development attack set."
            )

    separation["attack_overlap"] = sorted(
        training_attacks & validation_attacks
    )

    separation["training_attacks"] = sorted(
        training_attacks
    )

    separation["validation_attacks"] = sorted(
        validation_attacks
    )

    return separation


def save_manifest(path, records):
    if not records:
        raise RuntimeError(
            "Cannot save an empty fold manifest."
        )

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0]),
        )

        writer.writeheader()
        writer.writerows(records)

    temporary_path.replace(path)

    return {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": get_file_hash(path),
    }


def build_fold(
    fold_name,
    train_records,
    dev_records,
    held_out_attack=None,
):
    if held_out_attack is None:
        training = list(train_records)

        validation = list(dev_records)

    else:
        training = [
            record
            for record in train_records
            if record["attack_id"] != held_out_attack
        ]

        validation = [
            record
            for record in dev_records
            if int(record["label"]) == 0
            or record["attack_id"] == held_out_attack
        ]

    separation = verify_separation(
        training,
        validation,
        held_out_attack,
    )

    training_summary = summarize_records(
        training
    )

    validation_summary = summarize_records(
        validation
    )

    if held_out_attack is not None:
        if training_summary["recordings"] != 21580:
            raise RuntimeError(
                "Unexpected fold training count."
            )

        if validation_summary["recordings"] != 6264:
            raise RuntimeError(
                "Unexpected fold validation count."
            )

        if training_summary["bonafide_recordings"] != 2580:
            raise RuntimeError(
                "Unexpected training bona fide count."
            )

        if validation_summary["bonafide_recordings"] != 2548:
            raise RuntimeError(
                "Unexpected validation bona fide count."
            )

        if training_summary["spoof_recordings"] != 19000:
            raise RuntimeError(
                "Unexpected training spoof count."
            )

        if validation_summary["spoof_recordings"] != 3716:
            raise RuntimeError(
                "Unexpected validation spoof count."
            )

    else:
        if training_summary["recordings"] != 25380:
            raise RuntimeError(
                "Unexpected full training count."
            )

        if validation_summary["recordings"] != 24844:
            raise RuntimeError(
                "Unexpected full development count."
            )

    fold_path = FOLD_DIR / fold_name

    fold_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    training_manifest = save_manifest(
        fold_path / "train.csv",
        training,
    )

    validation_manifest = save_manifest(
        fold_path / "val.csv",
        validation,
    )

    result = {
        "fold": fold_name,
        "held_out_attack": held_out_attack,
        "training": training_summary,
        "validation": validation_summary,
        "separation": separation,
        "training_manifest": training_manifest,
        "validation_manifest": validation_manifest,
        "evaluation_partition_used": False,
    }

    configuration_path = (
        fold_path / "fold_config.json"
    )

    temporary_path = (
        configuration_path.with_suffix(".tmp")
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_path.replace(
        configuration_path
    )

    print("=" * 78)
    print(f"Fold: {fold_name}")

    print(
        f"Held-Out Attack: "
        f"{held_out_attack or 'None'}"
    )

    print(
        f"Training Recordings: "
        f"{training_summary['recordings']}"
    )

    print(
        f"Training Segments: "
        f"{training_summary['segments']}"
    )

    print(
        f"Validation Recordings: "
        f"{validation_summary['recordings']}"
    )

    print(
        f"Validation Segments: "
        f"{validation_summary['segments']}"
    )

    print(
        f"Training Attacks: "
        f"{separation['training_attacks']}"
    )

    print(
        f"Validation Attacks: "
        f"{separation['validation_attacks']}"
    )

    print(
        f"Positive Class Weight: "
        f"{training_summary['positive_class_weight']:.8f}"
    )

    print("Recording Separation: PASSED")
    print("Speaker Separation: PASSED")
    print("Waveform Separation: PASSED")

    print(
        "Attack Separation: "
        + (
            "PASSED"
            if held_out_attack is not None
            else "Not Applicable - Known Attacks"
        )
    )

    return result


def verify_fold_coverage(
    folds,
    train_records,
    dev_records,
):
    train_spoof_ids = {
        record["audio_id"]
        for record in train_records
        if int(record["label"]) == 1
    }

    dev_spoof_ids = {
        record["audio_id"]
        for record in dev_records
        if int(record["label"]) == 1
    }

    train_usage = Counter()

    validation_usage = Counter()

    for fold in folds:
        training = read_csv(
            ROOT
            / fold["training_manifest"]["path"]
        )

        validation = read_csv(
            ROOT
            / fold["validation_manifest"]["path"]
        )

        train_usage.update(
            {
                record["audio_id"]
                for record in training
                if int(record["label"]) == 1
            }
        )

        validation_usage.update(
            {
                record["audio_id"]
                for record in validation
                if int(record["label"]) == 1
            }
        )

    if set(train_usage) != train_spoof_ids:
        raise RuntimeError(
            "Incomplete training spoof coverage."
        )

    if set(validation_usage) != dev_spoof_ids:
        raise RuntimeError(
            "Incomplete validation spoof coverage."
        )

    if any(
        count != 5
        for count in train_usage.values()
    ):
        raise RuntimeError(
            "Incorrect training fold participation."
        )

    if any(
        count != 1
        for count in validation_usage.values()
    ):
        raise RuntimeError(
            "Incorrect validation fold participation."
        )

    print("=" * 78)
    print("Cross-Fold Coverage Verification")
    print("=" * 78)

    print(
        f"Training Spoof Recordings: "
        f"{len(train_spoof_ids)}"
    )

    print(
        f"Development Spoof Recordings: "
        f"{len(dev_spoof_ids)}"
    )

    print("Training Spoof Participation: 5 Folds Each")
    print("Validation Spoof Participation: 1 Fold Each")
    print("Cross-Fold Coverage: PASSED")

    return {
        "training_spoof_recordings": len(
            train_spoof_ids
        ),
        "validation_spoof_recordings": len(
            dev_spoof_ids
        ),
        "training_participation_per_recording": 5,
        "validation_participation_per_recording": 1,
        "verification_status": "passed",
    }


def main():
    start_time = time.perf_counter()

    print("DeepTrace AI - Audio V2 Fold Construction")
    print("=" * 78)
    print("Method: Leave-One-Attack-Out")
    print("Attack-Disjoint Folds: 6")
    print("Full Training Configuration: 1")
    print("Feature Representations: Log-Mel and LFCC")
    print("Evaluation Partition: Excluded")
    print("=" * 78)

    verify_integrity_report()

    train_records = load_aligned_records(
        "train"
    )

    dev_records = load_aligned_records(
        "dev"
    )

    folds = []

    for attack in ATTACKS:
        fold = build_fold(
            fold_name=f"holdout_{attack}",
            train_records=train_records,
            dev_records=dev_records,
            held_out_attack=attack,
        )

        folds.append(fold)

    coverage = verify_fold_coverage(
        folds,
        train_records,
        dev_records,
    )

    full_configuration = build_fold(
        fold_name="full",
        train_records=train_records,
        dev_records=dev_records,
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    source_fingerprints = {}

    for split in ("train", "dev"):
        source_fingerprints[split] = {
            "log_mel_manifest_sha256": get_file_hash(
                FEATURE_MANIFESTS[split]
            ),
            "lfcc_manifest_sha256": get_file_hash(
                LFCC_FEATURE_DIR
                / split
                / "manifest.csv"
            ),
        }

    report = {
        "dataset": "ASVspoof 2019 LA",
        "method": "leave_one_attack_out",
        "attack_disjoint_folds": len(folds),
        "full_training_configurations": 1,
        "feature_representations": [
            "log_mel",
            "lfcc",
        ],
        "source_manifest_fingerprints": (
            source_fingerprints
        ),
        "evaluation_partition_used": False,
        "folds": folds,
        "full_configuration": full_configuration,
        "cross_fold_coverage": coverage,
        "processing_seconds": elapsed,
    }

    report_path = (
        FOLD_DIR / "fold_summary.json"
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

    print("=" * 78)
    print("Audio V2 Fold Construction Summary")
    print("=" * 78)
    print(f"Attack-Disjoint Folds: {len(folds)}")
    print("Full Training Configurations: 1")
    print("Feature Array Duplication: None")
    print("Evaluation Partition Used: False")
    print(f"Total Duration: {elapsed:.3f}s")
    print(f"Fold Summary: {report_path}")
    print("Audio V2 Fold Construction: COMPLETED")


if __name__ == "__main__":
    main()