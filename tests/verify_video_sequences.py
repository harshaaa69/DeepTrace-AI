import csv
import hashlib
import math
from collections import Counter
from itertools import combinations

import numpy as np

from PIL import Image, ImageDraw
from tqdm import tqdm

from ml.video.config import (
    ROOT,
    SOURCE_MANIFESTS,
    SEQUENCE_MANIFESTS,
    SEQUENCE_DIR,
    SEQUENCE_LENGTH,
    IMAGE_SIZE,
    REPORT_DIR,
)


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


def verify_sequence(record):
    path = ROOT / record["path"]

    with np.load(
        path,
        allow_pickle=False,
    ) as sequence:
        required_keys = {
            "frames",
            "frame_indices",
            "timestamps",
            "bounding_boxes",
            "crop_boxes",
            "detection_scores",
            "fps",
            "total_video_frames",
            "duration_seconds",
        }

        if not required_keys.issubset(
            sequence.files
        ):
            raise ValueError(
                "Required sequence fields are missing."
            )

        frames = sequence["frames"]
        indices = sequence["frame_indices"]
        timestamps = sequence["timestamps"]
        bounding_boxes = sequence["bounding_boxes"]
        crop_boxes = sequence["crop_boxes"]
        detection_scores = sequence["detection_scores"]

        fps = float(sequence["fps"].item())

        total_frames = int(
            sequence["total_video_frames"].item()
        )

        duration = float(
            sequence["duration_seconds"].item()
        )

        expected_shape = (
            SEQUENCE_LENGTH,
            IMAGE_SIZE,
            IMAGE_SIZE,
            3,
        )

        if frames.shape != expected_shape:
            raise ValueError(
                f"Invalid frame shape: {frames.shape}"
            )

        if frames.dtype != np.uint8:
            raise ValueError(
                "Invalid frame data type."
            )

        if indices.shape != (SEQUENCE_LENGTH,):
            raise ValueError(
                "Invalid frame index shape."
            )

        if not np.issubdtype(
            indices.dtype,
            np.integer,
        ):
            raise ValueError(
                "Frame indices must be integers."
            )

        if not np.all(np.diff(indices) > 0):
            raise ValueError(
                "Frame indices are not strictly increasing."
            )

        if total_frames < SEQUENCE_LENGTH:
            raise ValueError(
                "Invalid original frame count."
            )

        if indices.min() < 0 or indices.max() >= total_frames:
            raise ValueError(
                "Frame indices are out of bounds."
            )

        expected_indices = np.linspace(
            0,
            total_frames - 1,
            SEQUENCE_LENGTH,
            dtype=np.int64,
        )

        if not np.array_equal(
            indices,
            expected_indices,
        ):
            raise ValueError(
                "Uniform frame sampling mismatch."
            )

        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(
                "Invalid video FPS."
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
                "Timestamps are not strictly increasing."
            )

        if not np.allclose(
            timestamps,
            indices / fps,
        ):
            raise ValueError(
                "Timestamp and frame index mismatch."
            )

        if not math.isfinite(duration):
            raise ValueError(
                "Invalid video duration."
            )

        if not math.isclose(
            duration,
            total_frames / fps,
            rel_tol=1e-6,
        ):
            raise ValueError(
                "Video duration mismatch."
            )

        if int(record["sequence_length"]) != SEQUENCE_LENGTH:
            raise ValueError(
                "Manifest sequence length mismatch."
            )

        if int(record["total_video_frames"]) != total_frames:
            raise ValueError(
                "Manifest frame count mismatch."
            )

        if not math.isclose(
            float(record["fps"]),
            fps,
            rel_tol=1e-6,
        ):
            raise ValueError(
                "Manifest FPS mismatch."
            )

        if not math.isclose(
            float(record["duration_seconds"]),
            duration,
            rel_tol=1e-6,
        ):
            raise ValueError(
                "Manifest duration mismatch."
            )

        for boxes in (
            bounding_boxes,
            crop_boxes,
        ):
            if boxes.shape != (SEQUENCE_LENGTH, 4):
                raise ValueError(
                    "Invalid bounding box shape."
                )

            if not np.isfinite(boxes).all():
                raise ValueError(
                    "Invalid bounding box values."
                )

            if np.any(boxes < 0):
                raise ValueError(
                    "Negative bounding box coordinates."
                )

            if np.any(boxes[:, 2] <= boxes[:, 0]):
                raise ValueError(
                    "Invalid bounding box width."
                )

            if np.any(boxes[:, 3] <= boxes[:, 1]):
                raise ValueError(
                    "Invalid bounding box height."
                )

        if detection_scores.shape != (SEQUENCE_LENGTH,):
            raise ValueError(
                "Invalid detection score shape."
            )

        if not np.isfinite(
            detection_scores
        ).all():
            raise ValueError(
                "Invalid detection scores."
            )

        if np.any(detection_scores < 0.0):
            raise ValueError(
                "Negative detection score."
            )

        if np.any(detection_scores > 1.0):
            raise ValueError(
                "Detection score exceeds one."
            )

        sequence_hash = hashlib.sha256(
            frames.tobytes()
        ).hexdigest()

        return sequence_hash


def verify_split(split):
    records = load_manifest(
        SEQUENCE_MANIFESTS[split]
    )

    source_records = load_manifest(
        SOURCE_MANIFESTS[split]
    )

    source_lookup = {
        record["path"]: record
        for record in source_records
    }

    errors = []
    sequence_paths = set()
    video_paths = set()
    source_ids = set()
    group_ids = set()
    sequence_hashes = set()
    category_counts = Counter()
    label_counts = Counter()

    if len(records) != EXPECTED_COUNTS[split]:
        errors.append(
            "Unexpected sequence count."
        )

    for record in tqdm(
        records,
        desc=f"Verifying {split.upper()}",
    ):
        try:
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
                    "Incorrect classification label."
                )

            if record["split"] != split:
                raise ValueError(
                    "Incorrect dataset split."
                )

            if record["path"] in sequence_paths:
                raise ValueError(
                    "Duplicate sequence path."
                )

            sequence_paths.add(
                record["path"]
            )

            if record["video_path"] in video_paths:
                raise ValueError(
                    "Duplicate source video."
                )

            video_paths.add(
                record["video_path"]
            )

            original = source_lookup.get(
                record["video_path"]
            )

            if original is None:
                raise ValueError(
                    "Video missing from source manifest."
                )

            for field in (
                "label",
                "category",
                "source_ids",
                "group_id",
                "split",
            ):
                if record[field] != original[field]:
                    raise ValueError(
                        f"Source metadata mismatch: {field}"
                    )

            sequence_hash = verify_sequence(
                record
            )

            if sequence_hash in sequence_hashes:
                raise ValueError(
                    "Duplicate video sequence."
                )

            sequence_hashes.add(
                sequence_hash
            )

            source_ids.update(
                record["source_ids"].split("|")
            )

            group_ids.add(
                record["group_id"]
            )

            category_counts[category] += 1
            label_counts[label] += 1

        except (
            ValueError,
            OSError,
            KeyError,
        ) as error:
            errors.append(
                f"{record['path']}: {error}"
            )

    if video_paths != set(source_lookup):
        errors.append(
            "Source and sequence manifest coverage mismatch."
        )

    expected_per_category = (
        EXPECTED_COUNTS[split] // len(CATEGORIES)
    )

    for category in CATEGORIES:
        if category_counts[category] != expected_per_category:
            errors.append(
                f"Unexpected category count: {category}"
            )

    actual_files = {
        path.relative_to(ROOT).as_posix()
        for path in (SEQUENCE_DIR / split).rglob("*.npz")
    }

    if actual_files != sequence_paths:
        errors.append(
            "Saved sequence files and manifest paths do not match."
        )

    print("-" * 72)
    print(f"Split: {split.upper()}")
    print(f"Total Sequences: {len(records)}")
    print(f"Real Sequences: {label_counts[0]}")
    print(f"Fake Sequences: {label_counts[1]}")
    print(f"Unique Sequence Hashes: {len(sequence_hashes)}")
    print(f"Total Frames: {len(sequence_hashes) * SEQUENCE_LENGTH}")
    print(f"Verification Errors: {len(errors)}")

    for error in errors:
        print(f"ERROR: {error}")

    return {
        "records": records,
        "source_ids": source_ids,
        "group_ids": group_ids,
        "sequence_hashes": sequence_hashes,
        "errors": errors,
    }


def create_preview(records):
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected = {}

    for record in records:
        category = record["category"]

        if category not in selected:
            selected[category] = record

    preview_indices = np.linspace(
        0,
        SEQUENCE_LENGTH - 1,
        8,
        dtype=np.int64,
    )

    tile_size = 150
    label_width = 130
    gap = 5
    row_height = tile_size + 30

    canvas = Image.new(
        "RGB",
        (
            label_width + 8 * (tile_size + gap),
            30 + len(CATEGORIES) * row_height,
        ),
        "white",
    )

    draw = ImageDraw.Draw(canvas)

    draw.text(
        (10, 8),
        "DeepTrace AI - Temporal Sequence Preview",
        fill="black",
    )

    for row, category in enumerate(CATEGORIES):
        record = selected[category]

        with np.load(
            ROOT / record["path"],
            allow_pickle=False,
        ) as sequence:
            frames = sequence["frames"]
            timestamps = sequence["timestamps"]

            y = 30 + row * row_height

            draw.text(
                (10, y + tile_size // 2),
                category,
                fill="black",
            )

            for column, index in enumerate(
                preview_indices
            ):
                frame = Image.fromarray(
                    frames[index]
                ).resize(
                    (tile_size, tile_size),
                    Image.Resampling.BILINEAR,
                )

                x = (
                    label_width
                    + column * (tile_size + gap)
                )

                canvas.paste(
                    frame,
                    (x, y),
                )

                draw.text(
                    (x + 5, y + tile_size + 5),
                    f"{timestamps[index]:.2f}s",
                    fill="black",
                )

    output_path = (
        REPORT_DIR / "video_sequence_preview.jpg"
    )

    canvas.save(
        output_path,
        quality=95,
    )

    return output_path


def main():
    print("DeepTrace AI - Video Sequence Verification")
    print("=" * 72)

    results = {}

    total_errors = 0

    for split in SPLITS:
        result = verify_split(split)

        results[split] = result

        total_errors += len(
            result["errors"]
        )

    print("=" * 72)
    print("Cross-Split Leakage Verification")
    print("=" * 72)

    for first, second in combinations(
        SPLITS,
        2,
    ):
        for key, description in (
            ("source_ids", "Source ID"),
            ("group_ids", "Source Group"),
            ("sequence_hashes", "Sequence Hash"),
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

    total_sequences = sum(
        len(result["records"])
        for result in results.values()
    )

    print("=" * 72)
    print(f"Total Sequences: {total_sequences}")
    print(
        f"Total Facial Frames: "
        f"{total_sequences * SEQUENCE_LENGTH}"
    )
    print(f"Total Verification Errors: {total_errors}")

    if total_errors > 0:
        raise SystemExit(
            "Video Sequence Verification: FAILED"
        )

    preview_path = create_preview(
        results["train"]["records"]
    )

    print(f"Sample Preview: {preview_path}")
    print("Video Sequence Verification: PASSED")


if __name__ == "__main__":
    main()