import argparse
import csv
import hashlib
import json
import shutil
import time

from collections import Counter, defaultdict

import numpy as np
import soundfile as sf

from tqdm import tqdm

from ml.audio.config import FEATURE_MANIFESTS

from ml.audio_v2.config import (
    ROOT,
    REPORT_DIR,
    LFCC_FEATURE_DIR,
    SAMPLE_RATE,
    NUM_SAMPLES,
    N_FFT,
    WIN_LENGTH,
    HOP_LENGTH,
    LOG_EPSILON,
    LINEAR_FILTERS,
    LFCC_COEFFICIENTS,
    LFCC_F_MIN,
    LFCC_F_MAX,
    LFCC_POWER,
    SPECTROGRAM_FRAMES,
)

from ml.audio_v2.lfcc import LFCCExtractor


EXPECTED_COUNTS = {
    "train": {
        "recordings": 25380,
        "segments": 34036,
    },
    "dev": {
        "recordings": 24844,
        "segments": 34047,
    },
    "eval": {
        "recordings": 71237,
        "segments": 91386,
    },
}

RESERVED_DISK_BYTES = 5 * 1024 ** 3


def get_file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def get_feature_configuration():
    return {
        "representation": "LFCC",
        "sample_rate": SAMPLE_RATE,
        "segment_samples": NUM_SAMPLES,
        "n_fft": N_FFT,
        "win_length": WIN_LENGTH,
        "hop_length": HOP_LENGTH,
        "linear_filters": LINEAR_FILTERS,
        "lfcc_coefficients": LFCC_COEFFICIENTS,
        "f_min": LFCC_F_MIN,
        "f_max": LFCC_F_MAX,
        "power": LFCC_POWER,
        "log_epsilon": LOG_EPSILON,
        "window": "hann",
        "center": True,
        "pad_mode": "constant",
        "filter_normalization": "unit_sum",
        "logarithm": "natural",
        "dct_type": 2,
        "dct_normalization": "ortho",
        "include_c0": True,
        "spectrogram_frames": SPECTROGRAM_FRAMES,
        "dtype": "float32",
    }


def load_manifest(split):
    if split not in EXPECTED_COUNTS:
        raise ValueError(
            "Only train, dev and eval partitions are permitted."
        )

    path = FEATURE_MANIFESTS[split]

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        records = list(csv.DictReader(file))

    expected = EXPECTED_COUNTS[split]

    if len(records) != expected["segments"]:
        raise RuntimeError(
            f"Unexpected segment count for {split}."
        )

    grouped = defaultdict(list)

    for index, record in enumerate(records):
        if record["split"] != split:
            raise RuntimeError(
                "Incorrect feature partition."
            )

        if int(record["feature_index"]) != index:
            raise RuntimeError(
                "Feature index mismatch."
            )

        if int(record["label"]) not in (0, 1):
            raise RuntimeError(
                "Invalid recording label."
            )

        grouped[record["audio_id"]].append(record)

    if len(grouped) != expected["recordings"]:
        raise RuntimeError(
            "Unexpected recording count."
        )

    for audio_id, segments in grouped.items():
        segment_count = len(segments)

        indices = [
            int(segment["segment_index"])
            for segment in segments
        ]

        if indices != list(range(segment_count)):
            raise RuntimeError(
                f"Segment ordering mismatch: {audio_id}"
            )

        weights = [
            float(segment["recording_weight"])
            for segment in segments
        ]

        if not np.allclose(
            weights,
            1.0 / segment_count,
            rtol=0,
            atol=1e-8,
        ):
            raise RuntimeError(
                f"Recording weight mismatch: {audio_id}"
            )

        first = segments[0]

        for segment in segments:
            if int(segment["recording_segment_count"]) != segment_count:
                raise RuntimeError(
                    f"Segment count mismatch: {audio_id}"
                )

            for field in (
                "audio_path",
                "audio_sha256",
                "recording_samples",
                "speaker_id",
                "attack_id",
                "label",
            ):
                if segment[field] != first[field]:
                    raise RuntimeError(
                        f"Inconsistent {field}: {audio_id}"
                    )

    return records, grouped


def select_smoke_recordings(grouped):
    selected = {}

    for audio_id, records in grouped.items():
        attack = records[0]["attack_id"]

        if attack not in selected:
            selected[attack] = (
                audio_id,
                records,
            )

    split = next(iter(grouped.values()))[0]["split"]

    expected_categories = 14 if split == "eval" else 7

    if len(selected) != expected_categories:
        raise RuntimeError(
            "Unexpected number of recording categories."
        )

    return {
        audio_id: records
        for audio_id, records in selected.values()
    }


def load_waveform(record):
    path = ROOT / record["audio_path"]

    waveform, sample_rate = sf.read(
        path,
        dtype="float32",
        always_2d=True,
    )

    if sample_rate != SAMPLE_RATE:
        raise RuntimeError(
            "Unexpected sampling rate."
        )

    if waveform.shape[1] != 1:
        raise RuntimeError(
            "Expected mono recording."
        )

    waveform = np.ascontiguousarray(
        waveform[:, 0],
        dtype=np.float32,
    )

    if waveform.size == 0:
        raise RuntimeError(
            "Empty audio recording."
        )

    if not np.isfinite(waveform).all():
        raise RuntimeError(
            "Non-finite audio waveform."
        )

    if not np.any(waveform):
        raise RuntimeError(
            "Completely silent recording."
        )

    if len(waveform) != int(
        record["recording_samples"]
    ):
        raise RuntimeError(
            "Recording sample count mismatch."
        )

    waveform_hash = hashlib.sha256(
        waveform.tobytes()
    ).hexdigest()

    if waveform_hash != record["audio_sha256"]:
        raise RuntimeError(
            f"Waveform fingerprint mismatch: "
            f"{record['audio_id']}"
        )

    return waveform


def prepare_segment(waveform, record):
    start = int(record["start_sample"])
    end = int(record["end_sample"])

    valid_samples = int(
        record["valid_samples"]
    )

    padded_samples = int(
        record["padded_samples"]
    )

    if not 0 <= start < end <= len(waveform):
        raise RuntimeError(
            "Invalid segment boundaries."
        )

    if end - start != valid_samples:
        raise RuntimeError(
            "Valid sample count mismatch."
        )

    if valid_samples + padded_samples != NUM_SAMPLES:
        raise RuntimeError(
            "Padded segment length mismatch."
        )

    segment = np.zeros(
        NUM_SAMPLES,
        dtype=np.float32,
    )

    segment[:valid_samples] = waveform[start:end]

    return segment


def check_disk_space(segment_count):
    LFCC_FEATURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    required_bytes = (
        segment_count
        * LFCC_COEFFICIENTS
        * SPECTROGRAM_FRAMES
        * np.dtype(np.float32).itemsize
    )

    free_bytes = shutil.disk_usage(
        LFCC_FEATURE_DIR
    ).free

    if free_bytes < required_bytes + RESERVED_DISK_BYTES:
        raise RuntimeError(
            "Insufficient disk space for LFCC extraction."
        )

    print(
        f"Required Feature Storage: "
        f"{required_bytes / 1024 ** 3:.3f} GiB"
    )

    print(
        f"Available Disk Space: "
        f"{free_bytes / 1024 ** 3:.3f} GiB"
    )


def extract_split(split, extractor, smoke):
    records, grouped = load_manifest(split)

    if smoke:
        grouped = select_smoke_recordings(
            grouped
        )

    segment_count = sum(
        len(items)
        for items in grouped.values()
    )

    output_dir = LFCC_FEATURE_DIR / split

    feature_path = output_dir / "features.npy"

    manifest_path = (
        output_dir / "manifest.csv"
    )

    temporary_features = (
        output_dir / "features.tmp.npy"
    )

    temporary_manifest = (
        output_dir / "manifest.tmp.csv"
    )

    feature_array = None

    if not smoke:
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        for path in (
            feature_path,
            manifest_path,
            temporary_features,
            temporary_manifest,
        ):
            if path.exists():
                raise FileExistsError(
                    f"Existing LFCC artifact: {path}"
                )

        check_disk_space(segment_count)

        feature_array = np.lib.format.open_memmap(
            temporary_features,
            mode="w+",
            dtype=np.float32,
            shape=(
                len(records),
                LFCC_COEFFICIENTS,
                SPECTROGRAM_FRAMES,
            ),
        )

    start_time = time.perf_counter()

    processed_indices = set()

    class_counts = Counter()

    minimum_value = float("inf")
    maximum_value = float("-inf")

    try:
        for audio_id, segments in tqdm(
            grouped.items(),
            desc=f"Extracting {split.upper()} LFCC",
        ):
            waveform = load_waveform(
                segments[0]
            )

            for record in segments:
                index = int(
                    record["feature_index"]
                )

                if index in processed_indices:
                    raise RuntimeError(
                        "Duplicate extracted feature index."
                    )

                segment = prepare_segment(
                    waveform,
                    record,
                )

                features = extractor.extract(
                    segment
                )

                if features.shape != (
                    LFCC_COEFFICIENTS,
                    SPECTROGRAM_FRAMES,
                ):
                    raise RuntimeError(
                        "Unexpected LFCC shape."
                    )

                if features.dtype != np.float32:
                    raise RuntimeError(
                        "Unexpected LFCC data type."
                    )

                if not np.isfinite(features).all():
                    raise RuntimeError(
                        "Non-finite LFCC features."
                    )

                minimum_value = min(
                    minimum_value,
                    float(features.min()),
                )

                maximum_value = max(
                    maximum_value,
                    float(features.max()),
                )

                if feature_array is not None:
                    feature_array[index] = features

                processed_indices.add(index)

                class_counts[
                    record["class_name"]
                ] += 1

        if len(processed_indices) != segment_count:
            raise RuntimeError(
                "Incomplete feature extraction."
            )

        if not smoke:
            if processed_indices != set(range(len(records))):
                raise RuntimeError(
                    "Incomplete feature index coverage."
                )

            if feature_array is None:
                raise RuntimeError(
                    "Feature storage is unavailable."
                )

            feature_array.flush()

            del feature_array

            relative_feature_path = (
                feature_path.relative_to(ROOT).as_posix()
            )

            rows = [
                {
                    **record,
                    "feature_path": relative_feature_path,
                    "feature_type": "lfcc",
                    "feature_rows": LFCC_COEFFICIENTS,
                    "feature_columns": SPECTROGRAM_FRAMES,
                }
                for record in records
            ]

            with temporary_manifest.open(
                "w",
                encoding="utf-8",
                newline="",
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=list(rows[0]),
                )

                writer.writeheader()
                writer.writerows(rows)

            temporary_features.replace(
                feature_path
            )

            temporary_manifest.replace(
                manifest_path
            )

    except BaseException:
        if "feature_array" in locals():
            del feature_array

        if not smoke:
            temporary_features.unlink(
                missing_ok=True
            )

            temporary_manifest.unlink(
                missing_ok=True
            )

        raise

    elapsed = (
        time.perf_counter() - start_time
    )

    result = {
        "split": split,
        "recordings": len(grouped),
        "segments": len(processed_indices),
        "feature_shape": [
            LFCC_COEFFICIENTS,
            SPECTROGRAM_FRAMES,
        ],
        "class_segment_counts": dict(class_counts),
        "minimum_feature_value": minimum_value,
        "maximum_feature_value": maximum_value,
        "source_manifest_sha256": get_file_hash(
            FEATURE_MANIFESTS[split]
        ),
        "processing_seconds": elapsed,
    }

    if not smoke:
        result.update(
            {
                "feature_path": feature_path.relative_to(
                    ROOT
                ).as_posix(),
                "manifest_path": manifest_path.relative_to(
                    ROOT
                ).as_posix(),
                "manifest_sha256": get_file_hash(
                    manifest_path
                ),
                "storage_bytes": feature_path.stat().st_size,
            }
        )

    print("=" * 78)
    print(f"Partition: {split.upper()}")
    print(f"Processed Recordings: {len(grouped)}")
    print(f"Generated LFCC Features: {len(processed_indices)}")

    print(
        f"Feature Shape: "
        f"({LFCC_COEFFICIENTS}, {SPECTROGRAM_FRAMES})"
    )

    print(f"Class Segment Counts: {dict(class_counts)}")
    print(f"Minimum Feature Value: {minimum_value:.6f}")
    print(f"Maximum Feature Value: {maximum_value:.6f}")
    print("Waveform Fingerprint Verification: PASSED")
    print("Feature Index Verification: PASSED")
    print(f"Processing Duration: {elapsed:.3f}s")

    if not smoke:
        print(f"Feature Storage: {feature_path}")
        print(f"Feature Manifest: {manifest_path}")

        print(
            f"Storage Size: "
            f"{feature_path.stat().st_size / 1024 ** 3:.3f} GiB"
        )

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
        ("train", "dev")
        if args.split == "all"
        else (args.split,)
    )

    print("DeepTrace AI - Audio V2 LFCC Feature Extraction")
    print("=" * 78)

    print(
        f"Mode: "
        f"{'Smoke Test' if args.smoke else 'Full Extraction'}"
    )

    print(f"Partitions: {', '.join(splits)}")
    print(f"Evaluation Partition: {'Included' if 'eval' in splits else 'Excluded'}")
    print(f"Sample Rate: {SAMPLE_RATE}")
    print(f"Linear Filters: {LINEAR_FILTERS}")
    print(f"LFCC Coefficients: {LFCC_COEFFICIENTS}")
    print(f"Time Frames: {SPECTROGRAM_FRAMES}")
    print("Data Type: Float32")
    print("Segment Alignment: Existing Log-Mel Manifest")
    print("Recording Weights: Preserved")
    print("=" * 78)

    extractor = LFCCExtractor()

    results = {}

    start_time = time.perf_counter()

    for split in splits:
        results[split] = extract_split(
            split,
            extractor,
            args.smoke,
        )

    elapsed = (
        time.perf_counter() - start_time
    )

    total_recordings = sum(
        result["recordings"]
        for result in results.values()
    )

    total_segments = sum(
        result["segments"]
        for result in results.values()
    )

    total_storage = sum(
        result.get("storage_bytes", 0)
        for result in results.values()
    )

    summary = {
        "mode": "smoke" if args.smoke else "full",
        "feature_configuration": get_feature_configuration(),
        "evaluation_partition_used": "eval" in splits,
        "total_recordings": total_recordings,
        "total_segments": total_segments,
        "total_storage_bytes": total_storage,
        "total_processing_seconds": elapsed,
        "splits": results,
    }

    print("=" * 78)
    print("LFCC Feature Extraction Summary")
    print("=" * 78)
    print(f"Total Recordings: {total_recordings}")
    print(f"Total LFCC Features: {total_segments}")
    print(f"Total Processing Duration: {elapsed:.3f}s")
    print(f"Evaluation Partition Used: {'eval' in splits}")

    if not args.smoke:
        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        report_path = (
            REPORT_DIR
            / f"lfcc_extraction_{args.split}.json"
        )

        temporary_path = report_path.with_suffix(
            ".tmp"
        )

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                summary,
                file,
                indent=4,
                allow_nan=False,
            )

        temporary_path.replace(
            report_path
        )

        print(
            f"Total Feature Storage: "
            f"{total_storage / 1024 ** 3:.3f} GiB"
        )

        print(f"Extraction Report: {report_path}")

    else:
        print("Smoke Test: No features or reports written.")

    print("LFCC Feature Extraction: COMPLETED")


if __name__ == "__main__":
    main()