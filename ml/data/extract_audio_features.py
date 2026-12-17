import argparse
import csv
import hashlib
import json
import shutil
import time

from collections import Counter

import numpy as np

from numpy.lib.format import open_memmap
from tqdm import tqdm

from ml.audio.config import (
    ROOT,
    AUDIO_MANIFESTS,
    MANIFEST_DIR,
    FEATURE_DIR,
    REPORT_DIR,
    NUM_SAMPLES,
    STRIDE_SAMPLES,
    SAMPLE_RATE,
    N_MELS,
    SPECTROGRAM_FRAMES,
)

from ml.audio.preprocessing import AudioPreprocessor


SPLITS = ("train", "dev", "eval")

FEATURE_FIELDS = [
    "feature_path",
    "feature_index",
    "audio_path",
    "audio_id",
    "speaker_id",
    "attack_id",
    "label",
    "class_name",
    "split",
    "audio_sha256",
    "recording_samples",
    "recording_duration_seconds",
    "recording_segment_count",
    "segment_index",
    "start_sample",
    "end_sample",
    "start_seconds",
    "end_seconds",
    "valid_samples",
    "padded_samples",
    "recording_weight",
]


def load_manifest(split):
    with AUDIO_MANIFESTS[split].open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        records = list(csv.DictReader(file))

    if not records:
        raise RuntimeError(
            f"Empty audio manifest: {split}"
        )

    audio_ids = set()

    for record in records:
        if record["split"] != split:
            raise RuntimeError(
                "Manifest split mismatch."
            )

        if record["audio_id"] in audio_ids:
            raise RuntimeError(
                "Duplicate recording identifier."
            )

        audio_ids.add(record["audio_id"])

        if int(record["label"]) not in (0, 1):
            raise ValueError(
                "Invalid audio label."
            )

        if int(record["num_samples"]) <= 0:
            raise ValueError(
                "Invalid recording sample count."
            )

    return records


def calculate_segment_count(num_samples):
    if num_samples <= NUM_SAMPLES:
        return 1

    remaining = num_samples - NUM_SAMPLES

    return 1 + (
        remaining + STRIDE_SAMPLES - 1
    ) // STRIDE_SAMPLES


def calculate_total_segments(records):
    return sum(
        calculate_segment_count(
            int(record["num_samples"])
        )
        for record in records
    )


def select_smoke_samples(records):
    selected = {}

    for record in records:
        category = record["attack_id"]

        if category not in selected:
            selected[category] = record

    return list(selected.values())


def verify_recording(record, result):
    metadata = result["metadata"]

    if metadata["sample_rate"] != SAMPLE_RATE:
        raise RuntimeError(
            "Preprocessed sample rate mismatch."
        )

    if metadata["channels"] != 1:
        raise RuntimeError(
            "Preprocessed channel mismatch."
        )

    if metadata["num_samples"] != int(
        record["num_samples"]
    ):
        raise RuntimeError(
            "Recording sample count mismatch."
        )

    waveform = result["waveform"]

    waveform_hash = hashlib.sha256(
        waveform.tobytes()
    ).hexdigest()

    if waveform_hash != record["audio_sha256"]:
        raise RuntimeError(
            f"Waveform integrity mismatch: "
            f"{record['audio_id']}"
        )

    expected_count = calculate_segment_count(
        int(record["num_samples"])
    )

    if result["segment_count"] != expected_count:
        raise RuntimeError(
            "Recording segment count mismatch."
        )


def verify_feature(feature):
    if feature.shape != (
        N_MELS,
        SPECTROGRAM_FRAMES,
    ):
        raise RuntimeError(
            "Unexpected spectrogram dimensions."
        )

    if feature.dtype != np.float32:
        raise RuntimeError(
            "Unexpected spectrogram data type."
        )

    if not np.isfinite(feature).all():
        raise RuntimeError(
            "Non-finite spectrogram values."
        )


def create_feature_record(
    record,
    segment,
    segment_count,
    feature_path,
    feature_index,
):
    return {
        "feature_path": feature_path.relative_to(
            ROOT
        ).as_posix(),
        "feature_index": feature_index,
        "audio_path": record["path"],
        "audio_id": record["audio_id"],
        "speaker_id": record["speaker_id"],
        "attack_id": record["attack_id"],
        "label": int(record["label"]),
        "class_name": record["class_name"],
        "split": record["split"],
        "audio_sha256": record["audio_sha256"],
        "recording_samples": int(
            record["num_samples"]
        ),
        "recording_duration_seconds": float(
            record["duration_seconds"]
        ),
        "recording_segment_count": segment_count,
        "segment_index": segment["segment_index"],
        "start_sample": segment["start_sample"],
        "end_sample": segment["end_sample"],
        "start_seconds": segment["start_seconds"],
        "end_seconds": segment["end_seconds"],
        "valid_samples": segment["valid_samples"],
        "padded_samples": segment["padded_samples"],
        "recording_weight": 1.0 / segment_count,
    }


def check_storage(total_segments):
    required_bytes = (
        total_segments
        * N_MELS
        * SPECTROGRAM_FRAMES
        * np.dtype(np.float32).itemsize
    )

    available_bytes = shutil.disk_usage(
        ROOT
    ).free

    reserve_bytes = 5 * 1024**3

    print(
        f"Required Feature Storage: "
        f"{required_bytes / 1024**3:.3f} GiB"
    )

    print(
        f"Available Disk Space: "
        f"{available_bytes / 1024**3:.3f} GiB"
    )

    if available_bytes < (
        required_bytes + reserve_bytes
    ):
        raise RuntimeError(
            "Insufficient disk space for feature extraction."
        )


def extract_split(split, preprocessor, smoke=False):
    records = load_manifest(split)

    if smoke:
        records = select_smoke_samples(records)

    total_segments = calculate_total_segments(
        records
    )

    feature_dir = FEATURE_DIR / split

    feature_path = (
        feature_dir / "spectrograms.npy"
    )

    manifest_path = (
        MANIFEST_DIR
        / f"audio_features_{split}.csv"
    )

    temporary_feature = (
        feature_dir / "spectrograms.tmp.npy"
    )

    temporary_manifest = (
        MANIFEST_DIR
        / f"audio_features_{split}.tmp.csv"
    )

    expected_shape = (
        total_segments,
        N_MELS,
        SPECTROGRAM_FRAMES,
    )

    if not smoke:
        feature_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        MANIFEST_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        for path in (
            feature_path,
            manifest_path,
            temporary_feature,
            temporary_manifest,
        ):
            if path.exists():
                raise FileExistsError(
                    f"Feature output already exists: {path}"
                )

    feature_array = None
    manifest_file = None
    writer = None

    feature_index = 0

    class_recordings = Counter()
    class_segments = Counter()
    attack_segments = Counter()

    minimum_value = float("inf")
    maximum_value = float("-inf")

    padded_segments = 0

    start_time = time.perf_counter()

    print("=" * 72)
    print(f"Split: {split.upper()}")
    print(f"Recordings: {len(records)}")
    print(f"Expected Spectrograms: {total_segments}")
    print(f"Array Shape: {expected_shape}")
    print("Data Type: Float32")

    try:
        if not smoke:
            feature_array = open_memmap(
                temporary_feature,
                mode="w+",
                dtype=np.float32,
                shape=expected_shape,
            )

            manifest_file = temporary_manifest.open(
                "w",
                encoding="utf-8",
                newline="",
            )

            writer = csv.DictWriter(
                manifest_file,
                fieldnames=FEATURE_FIELDS,
            )

            writer.writeheader()

        for record in tqdm(
            records,
            desc=f"Extracting {split.upper()}",
        ):
            result = preprocessor.process(
                ROOT / record["path"]
            )

            verify_recording(
                record,
                result,
            )

            segment_count = result[
                "segment_count"
            ]

            class_recordings[
                record["class_name"]
            ] += 1

            for segment in result["segments"]:
                feature = segment["spectrogram"]

                verify_feature(feature)

                minimum_value = min(
                    minimum_value,
                    float(feature.min()),
                )

                maximum_value = max(
                    maximum_value,
                    float(feature.max()),
                )

                class_segments[
                    record["class_name"]
                ] += 1

                attack_segments[
                    record["attack_id"]
                ] += 1

                padded_segments += int(
                    segment["padded_samples"] > 0
                )

                if not smoke:
                    if feature_array is None:
                        raise RuntimeError(
                            "Feature array is unavailable."
                        )

                    if writer is None:
                        raise RuntimeError(
                            "Manifest writer is unavailable."
                        )

                    feature_array[
                        feature_index
                    ] = feature

                    feature_record = (
                        create_feature_record(
                            record,
                            segment,
                            segment_count,
                            feature_path,
                            feature_index,
                        )
                    )

                    writer.writerow(
                        feature_record
                    )

                feature_index += 1

            if (
                not smoke
                and feature_array is not None
                and feature_index % 4096 < segment_count
            ):
                feature_array.flush()

        if feature_index != total_segments:
            raise RuntimeError(
                "Extracted feature count mismatch."
            )

        if feature_array is not None:
            feature_array.flush()

    finally:
        if manifest_file is not None:
            manifest_file.close()

        if feature_array is not None:
            del feature_array

    storage_bytes = 0

    if not smoke:
        temporary_feature.replace(
            feature_path
        )

        temporary_manifest.replace(
            manifest_path
        )

        storage_bytes = (
            feature_path.stat().st_size
        )

    elapsed = (
        time.perf_counter() - start_time
    )

    result = {
        "split": split,
        "recordings": len(records),
        "spectrograms": feature_index,
        "feature_shape": list(expected_shape),
        "dtype": "float32",
        "class_recordings": dict(
            class_recordings
        ),
        "class_segments": dict(
            class_segments
        ),
        "attack_segments": dict(
            sorted(attack_segments.items())
        ),
        "padded_segments": padded_segments,
        "minimum_feature_value": minimum_value,
        "maximum_feature_value": maximum_value,
        "storage_bytes": storage_bytes,
        "extraction_seconds": elapsed,
    }

    if not smoke:
        result["feature_path"] = (
            feature_path.relative_to(ROOT).as_posix()
        )

        result["manifest_path"] = (
            manifest_path.relative_to(ROOT).as_posix()
        )

    print("=" * 72)
    print(f"Processed Recordings: {len(records)}")
    print(f"Generated Spectrograms: {feature_index}")
    print(f"Class Recordings: {dict(class_recordings)}")
    print(f"Class Segments: {dict(class_segments)}")
    print(f"Padded Segments: {padded_segments}")
    print(f"Minimum Feature Value: {minimum_value:.6f}")
    print(f"Maximum Feature Value: {maximum_value:.6f}")
    print(f"Extraction Duration: {elapsed:.3f}s")

    if not smoke:
        print(f"Feature Array: {feature_path}")
        print(f"Feature Manifest: {manifest_path}")

        print(
            f"Feature Storage: "
            f"{storage_bytes / 1024**3:.3f} GiB"
        )

    print(f"{split.upper()} Feature Extraction: PASSED")

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    parser.add_argument(
        "--split",
        choices=("train", "dev", "eval", "all"),
        default="all",
    )

    args = parser.parse_args()

    splits = (
        SPLITS
        if args.split == "all"
        else (args.split,)
    )

    print("DeepTrace AI - Audio Feature Extraction")
    print("=" * 72)

    print(
        f"Mode: "
        f"{'Smoke Test' if args.smoke else 'Full Extraction'}"
    )

    print("Dataset: ASVspoof 2019 Logical Access")
    print("Feature Representation: Log-Mel Spectrogram")
    print("Storage Method: NumPy Memory Mapping")
    print(f"Spectrogram Shape: ({N_MELS}, {SPECTROGRAM_FRAMES})")
    print(f"Sample Rate: {SAMPLE_RATE}")
    print(f"Segment Samples: {NUM_SAMPLES}")
    print(f"Stride Samples: {STRIDE_SAMPLES}")
    print(f"Partitions: {', '.join(splits)}")
    print("=" * 72)

    if not args.smoke:
        planned_segments = sum(
            calculate_total_segments(
                load_manifest(split)
            )
            for split in splits
        )

        check_storage(
            planned_segments
        )

        for split in splits:
            feature_dir = FEATURE_DIR / split

            for path in (
                feature_dir / "spectrograms.npy",
                feature_dir / "spectrograms.tmp.npy",
                MANIFEST_DIR / f"audio_features_{split}.csv",
                MANIFEST_DIR / f"audio_features_{split}.tmp.csv",
            ):
                if path.exists():
                    raise FileExistsError(
                        f"Existing feature output: {path}"
                    )

    preprocessor = AudioPreprocessor()

    start_time = time.perf_counter()

    results = {}

    for split in splits:
        results[split] = extract_split(
            split,
            preprocessor,
            smoke=args.smoke,
        )

    total_recordings = sum(
        result["recordings"]
        for result in results.values()
    )

    total_spectrograms = sum(
        result["spectrograms"]
        for result in results.values()
    )

    total_storage = sum(
        result["storage_bytes"]
        for result in results.values()
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    report = {
        "dataset": "ASVspoof 2019 LA",
        "feature_representation": "Log-Mel Spectrogram",
        "storage_method": "NumPy Memory Mapping",
        "sample_rate": SAMPLE_RATE,
        "segment_samples": NUM_SAMPLES,
        "stride_samples": STRIDE_SAMPLES,
        "mel_bands": N_MELS,
        "spectrogram_frames": SPECTROGRAM_FRAMES,
        "dtype": "float32",
        "total_recordings": total_recordings,
        "total_spectrograms": total_spectrograms,
        "total_storage_bytes": total_storage,
        "total_extraction_seconds": elapsed,
        "splits": results,
    }

    print("=" * 72)
    print("Audio Feature Extraction Summary")
    print("=" * 72)
    print(f"Processed Recordings: {total_recordings}")
    print(f"Generated Spectrograms: {total_spectrograms}")
    print(f"Feature Shape: ({N_MELS}, {SPECTROGRAM_FRAMES})")
    print(f"Data Type: Float32")
    print(f"Total Duration: {elapsed:.3f}s")

    if args.smoke:
        print("Smoke Test: No feature arrays or manifests written.")

    else:
        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        report_name = (
            "feature_extraction_summary.json"
            if args.split == "all"
            else f"feature_extraction_{args.split}.json"
        )

        report_path = REPORT_DIR / report_name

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

        print(
            f"Total Feature Storage: "
            f"{total_storage / 1024**3:.3f} GiB"
        )

        print(f"Extraction Report: {report_path}")

    print("Audio Feature Extraction: COMPLETED")


if __name__ == "__main__":
    main()