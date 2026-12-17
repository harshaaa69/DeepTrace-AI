import argparse
import csv
import hashlib
import json
import time

from collections import Counter
from itertools import combinations

import numpy as np
import soundfile as sf

from tqdm import tqdm

from ml.audio.config import (
    ROOT,
    PROTOCOL_FILES,
    AUDIO_DIRECTORIES,
    AUDIO_MANIFESTS,
    EXPECTED_COUNTS,
    MANIFEST_DIR,
    REPORT_DIR,
    SAMPLE_RATE,
)


SPLITS = ("train", "dev", "eval")

FIELDS = [
    "path",
    "speaker_id",
    "audio_id",
    "attack_id",
    "label",
    "class_name",
    "split",
    "sample_rate",
    "channels",
    "num_samples",
    "duration_seconds",
    "audio_sha256",
]


def load_protocol(split):
    records = []

    protocol_path = PROTOCOL_FILES[split]

    with protocol_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            if not line.strip():
                continue

            fields = line.strip().split()

            if len(fields) != 5:
                raise ValueError(
                    f"Invalid protocol format at "
                    f"{split}:{line_number}"
                )

            (
                speaker_id,
                audio_id,
                _,
                attack_id,
                class_name,
            ) = fields

            if class_name not in (
                "bonafide",
                "spoof",
            ):
                raise ValueError(
                    f"Unknown audio class: {class_name}"
                )

            if class_name == "bonafide":
                if attack_id != "-":
                    raise ValueError(
                        "Invalid bona fide attack identifier."
                    )

            elif attack_id == "-":
                raise ValueError(
                    "Missing spoof attack identifier."
                )

            audio_path = (
                AUDIO_DIRECTORIES[split]
                / f"{audio_id}.flac"
            )

            records.append(
                {
                    "path": audio_path.relative_to(
                        ROOT
                    ).as_posix(),
                    "speaker_id": speaker_id,
                    "audio_id": audio_id,
                    "attack_id": attack_id,
                    "label": (
                        0 if class_name == "bonafide"
                        else 1
                    ),
                    "class_name": class_name,
                    "split": split,
                }
            )

    return records


def select_smoke_samples(records):
    selected = {}

    for record in records:
        key = record["attack_id"]

        if key not in selected:
            selected[key] = record

    return list(selected.values())


def inspect_audio(record):
    path = ROOT / record["path"]

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing audio file: {path}"
        )

    waveform, sample_rate = sf.read(
        path,
        dtype="float32",
        always_2d=True,
    )

    num_samples, channels = waveform.shape

    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"Unexpected sampling rate: {sample_rate}"
        )

    if channels != 1:
        raise ValueError(
            f"Unexpected channel count: {channels}"
        )

    if num_samples == 0:
        raise ValueError(
            "Empty audio waveform."
        )

    if not np.isfinite(waveform).all():
        raise ValueError(
            "Non-finite audio samples."
        )

    if not np.any(waveform):
        raise ValueError(
            "Completely silent waveform."
        )

    duration = num_samples / sample_rate

    audio_hash = hashlib.sha256(
        waveform.tobytes()
    ).hexdigest()

    return {
        **record,
        "sample_rate": sample_rate,
        "channels": channels,
        "num_samples": num_samples,
        "duration_seconds": duration,
        "audio_sha256": audio_hash,
    }


def save_manifest(split, records):
    output_path = AUDIO_MANIFESTS[split]

    temporary_path = output_path.with_suffix(
        ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS,
        )

        writer.writeheader()
        writer.writerows(records)

    temporary_path.replace(output_path)

    return output_path


def summarize_durations(records):
    durations = np.asarray(
        [
            record["duration_seconds"]
            for record in records
        ],
        dtype=np.float64,
    )

    return {
        "minimum": float(np.min(durations)),
        "maximum": float(np.max(durations)),
        "mean": float(np.mean(durations)),
        "median": float(np.median(durations)),
        "percentile_25": float(
            np.percentile(durations, 25)
        ),
        "percentile_75": float(
            np.percentile(durations, 75)
        ),
        "percentile_95": float(
            np.percentile(durations, 95)
        ),
        "below_four_seconds": int(
            np.sum(durations < 4)
        ),
        "at_least_four_seconds": int(
            np.sum(durations >= 4)
        ),
        "total_audio_hours": float(
            np.sum(durations) / 3600
        ),
    }


def verify_split(split, smoke):
    records = load_protocol(split)

    expected_counts = EXPECTED_COUNTS[split]

    protocol_counts = Counter(
        record["class_name"]
        for record in records
    )

    if dict(protocol_counts) != expected_counts:
        raise RuntimeError(
            f"Unexpected class distribution in {split}: "
            f"{dict(protocol_counts)}"
        )

    audio_ids = [
        record["audio_id"]
        for record in records
    ]

    if len(set(audio_ids)) != len(audio_ids):
        raise RuntimeError(
            f"Duplicate protocol audio IDs in {split}."
        )

    actual_ids = {
        path.stem
        for path in AUDIO_DIRECTORIES[
            split
        ].glob("*.flac")
    }

    expected_ids = set(audio_ids)

    missing_ids = expected_ids - actual_ids
    extra_ids = actual_ids - expected_ids

    if missing_ids:
        raise RuntimeError(
            f"Missing protocol audio files: {len(missing_ids)}"
        )

    if smoke:
        records = select_smoke_samples(
            records
        )

    verified = []
    errors = []

    start_time = time.perf_counter()

    for record in tqdm(
        records,
        desc=f"Verifying {split.upper()}",
    ):
        try:
            result = inspect_audio(record)

            verified.append(result)

        except (
            RuntimeError,
            ValueError,
            OSError,
        ) as error:
            errors.append(
                {
                    "audio_id": record["audio_id"],
                    "reason": str(error),
                }
            )

    if not verified:
        raise RuntimeError(
            f"No valid audio samples in {split}."
        )

    class_counts = Counter(
        record["class_name"]
        for record in verified
    )

    attack_counts = Counter(
        record["attack_id"]
        for record in verified
        if record["class_name"] == "spoof"
    )

    speaker_ids = {
        record["speaker_id"]
        for record in verified
    }

    sample_rates = Counter(
        record["sample_rate"]
        for record in verified
    )

    channel_counts = Counter(
        record["channels"]
        for record in verified
    )

    audio_hashes = {
        record["audio_sha256"]
        for record in verified
    }

    duration_statistics = summarize_durations(
        verified
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    print("=" * 72)
    print(f"Split: {split.upper()}")
    print(f"Official Protocol Entries: {len(expected_ids)}")
    print(f"Available Audio Files: {len(actual_ids)}")
    print(f"Excluded Extra Files: {len(extra_ids)}")
    print(f"Verified Audio Files: {len(verified)}")
    print(f"Verification Errors: {len(errors)}")
    print(f"Class Distribution: {dict(class_counts)}")
    print(f"Unique Speakers: {len(speaker_ids)}")
    print(f"Sample Rates: {dict(sample_rates)}")
    print(f"Channel Distribution: {dict(channel_counts)}")
    print(f"Unique Waveform Hashes: {len(audio_hashes)}")
    print(
        f"Repeated Waveform Hashes: "
        f"{len(verified) - len(audio_hashes)}"
    )

    print("-" * 72)
    print("Attack Distribution")

    for attack, count in sorted(
        attack_counts.items()
    ):
        print(f"{attack}: {count}")

    print("-" * 72)
    print("Audio Duration Statistics")

    for name, value in duration_statistics.items():
        if isinstance(value, int):
            print(f"{name}: {value}")

        else:
            print(f"{name}: {value:.4f}")

    print(f"Verification Duration: {elapsed:.2f}s")

    for error in errors:
        print(
            f"ERROR: {error['audio_id']} "
            f"| {error['reason']}"
        )

    return {
        "records": verified,
        "speaker_ids": speaker_ids,
        "audio_ids": {
            record["audio_id"]
            for record in verified
        },
        "audio_hashes": audio_hashes,
        "class_counts": dict(class_counts),
        "attack_counts": dict(attack_counts),
        "sample_rates": dict(sample_rates),
        "channel_counts": dict(channel_counts),
        "duration_statistics": duration_statistics,
        "extra_files": len(extra_ids),
        "errors": errors,
        "elapsed_seconds": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    MANIFEST_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("DeepTrace AI - ASVspoof 2019 LA Verification")
    print("=" * 72)

    print(
        f"Mode: "
        f"{'Smoke Test' if args.smoke else 'Full Verification'}"
    )

    print("Dataset: ASVspoof 2019 Logical Access")
    print("Partition Method: Official Protocols")
    print("Audio Verification: Full Waveform Decoding")
    print("=" * 72)

    start_time = time.perf_counter()

    results = {}

    for split in SPLITS:
        results[split] = verify_split(
            split,
            args.smoke,
        )

    print("=" * 72)
    print("Cross-Split Consistency Verification")
    print("=" * 72)

    overlap_results = {}

    total_errors = sum(
        len(result["errors"])
        for result in results.values()
    )

    for first, second in combinations(
        SPLITS,
        2,
    ):
        pair = f"{first}_{second}"

        overlap_results[pair] = {}

        for key, title in (
            ("speaker_ids", "Speaker ID"),
            ("audio_ids", "Audio ID"),
            ("audio_hashes", "Waveform Hash"),
        ):
            overlap = (
                results[first][key]
                & results[second][key]
            )

            overlap_results[pair][key] = len(
                overlap
            )

            print(
                f"{first.upper()} / {second.upper()} "
                f"{title} Overlap: {len(overlap)}"
            )

            total_errors += len(overlap)

    total_verified = sum(
        len(result["records"])
        for result in results.values()
    )

    total_hours = sum(
        result["duration_statistics"][
            "total_audio_hours"
        ]
        for result in results.values()
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    print("=" * 72)
    print("Audio Dataset Verification Summary")
    print("=" * 72)

    print(f"Verified Audio Files: {total_verified}")
    print(f"Total Audio Hours: {total_hours:.4f}")
    print(f"Total Verification Errors: {total_errors}")
    print(f"Total Duration: {elapsed:.2f}s")

    if total_errors > 0:
        raise SystemExit(
            "Dataset verification requires review."
        )

    if args.smoke:
        print("Smoke Test: No manifests written.")

    else:
        report = {
            "dataset": "ASVspoof 2019 LA",
            "partition_method": "Official Protocols",
            "total_verified_files": total_verified,
            "total_audio_hours": total_hours,
            "cross_split_overlap": overlap_results,
            "verification_errors": total_errors,
            "duration_seconds": elapsed,
            "splits": {},
        }

        for split, result in results.items():
            manifest_path = save_manifest(
                split,
                result["records"],
            )

            report["splits"][split] = {
                "verified_files": len(result["records"]),
                "unique_speakers": len(result["speaker_ids"]),
                "unique_waveform_hashes": len(result["audio_hashes"]),
                "class_counts": result["class_counts"],
                "attack_counts": result["attack_counts"],
                "sample_rates": result["sample_rates"],
                "channel_counts": result["channel_counts"],
                "duration_statistics": result["duration_statistics"],
                "excluded_extra_files": result["extra_files"],
            }

            print(f"Manifest: {manifest_path.name}")

        report_path = (
            REPORT_DIR / "dataset_verification.json"
        )

        with report_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                report,
                file,
                indent=4,
                allow_nan=False,
            )

        print(f"Verification Report: {report_path}")

    print("Audio Dataset Verification: PASSED")


if __name__ == "__main__":
    main()