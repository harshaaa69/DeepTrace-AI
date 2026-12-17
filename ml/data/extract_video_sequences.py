import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from tqdm import tqdm

from ml.video.config import (
    ROOT,
    SOURCE_MANIFESTS,
    SEQUENCE_MANIFESTS,
    SEQUENCE_DIR,
    SEQUENCE_LENGTH,
    IMAGE_SIZE,
)

from ml.utils.face_detector import YuNetFaceDetector


FIELDS = [
    "path",
    "video_path",
    "label",
    "category",
    "source_ids",
    "group_id",
    "split",
    "sequence_length",
    "fps",
    "total_video_frames",
    "duration_seconds",
]


def load_manifest(path):
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def save_manifest(path, records):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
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

    temporary_path.replace(path)


def select_smoke_samples(records):
    selected = {}

    for record in records:
        category = record["category"]

        if category not in selected:
            selected[category] = record

    return list(selected.values())


def extract_sequence(video_path, detector):
    capture = cv2.VideoCapture(
        str(video_path)
    )

    try:
        if not capture.isOpened():
            raise RuntimeError(
                "Unable to open video."
            )

        total_frames = int(
            capture.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        fps = float(
            capture.get(
                cv2.CAP_PROP_FPS
            )
        )

        if total_frames < SEQUENCE_LENGTH:
            raise RuntimeError(
                "Video contains insufficient frames."
            )

        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(
                "Invalid video FPS."
            )

        frame_indices = np.linspace(
            0,
            total_frames - 1,
            SEQUENCE_LENGTH,
            dtype=np.int64,
        )

        if len(np.unique(frame_indices)) != SEQUENCE_LENGTH:
            raise RuntimeError(
                "Duplicate sampling indices detected."
            )

        frames = []
        bounding_boxes = []
        crop_boxes = []
        detection_scores = []

        for frame_index in frame_indices:
            success = capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(frame_index),
            )

            if not success:
                raise RuntimeError(
                    f"Unable to seek frame {frame_index}."
                )

            success, frame = capture.read()

            if not success or frame is None:
                raise RuntimeError(
                    f"Unable to decode frame {frame_index}."
                )

            faces = detector.detect(frame)

            if not faces:
                raise RuntimeError(
                    f"No face detected at frame {frame_index}."
                )

            face = faces[0]

            rgb_face = cv2.cvtColor(
                face.image,
                cv2.COLOR_BGR2RGB,
            )

            frames.append(rgb_face)
            bounding_boxes.append(face.bounding_box)
            crop_boxes.append(face.crop_box)
            detection_scores.append(face.detection_score)

        sequence = np.stack(
            frames,
            axis=0,
        )

        expected_shape = (
            SEQUENCE_LENGTH,
            IMAGE_SIZE,
            IMAGE_SIZE,
            3,
        )

        if sequence.shape != expected_shape:
            raise RuntimeError(
                f"Unexpected sequence shape: {sequence.shape}"
            )

        if sequence.dtype != np.uint8:
            raise RuntimeError(
                "Invalid sequence data type."
            )

        return {
            "frames": sequence,
            "frame_indices": frame_indices,
            "timestamps": (
                frame_indices.astype(np.float64) / fps
            ),
            "bounding_boxes": np.asarray(
                bounding_boxes,
                dtype=np.int32,
            ),
            "crop_boxes": np.asarray(
                crop_boxes,
                dtype=np.int32,
            ),
            "detection_scores": np.asarray(
                detection_scores,
                dtype=np.float32,
            ),
            "fps": fps,
            "total_video_frames": total_frames,
            "duration_seconds": total_frames / fps,
        }

    finally:
        capture.release()


def save_sequence(path, sequence):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        ".tmp"
    )

    with temporary_path.open("wb") as file:
        np.savez(
            file,
            **sequence,
        )

    temporary_path.replace(path)


def process_split(split, detector, smoke):
    records = load_manifest(
        SOURCE_MANIFESTS[split]
    )

    if smoke:
        records = select_smoke_samples(
            records
        )

    results = []
    failures = []

    category_counts = Counter()

    progress = tqdm(
        records,
        desc=f"Processing {split.upper()}",
    )

    for record in progress:
        video_path = ROOT / record["path"]

        try:
            if record["split"] != split:
                raise RuntimeError(
                    "Source manifest split mismatch."
                )

            sequence = extract_sequence(
                video_path,
                detector,
            )

            category = record["category"]
            label = int(record["label"])

            category_counts[category] += 1

            if not smoke:
                output_path = (
                    SEQUENCE_DIR
                    / split
                    / category
                    / f"{video_path.stem}.npz"
                )

                save_sequence(
                    output_path,
                    sequence,
                )

                results.append(
                    {
                        "path": (
                            output_path.relative_to(ROOT)
                            .as_posix()
                        ),
                        "video_path": record["path"],
                        "label": label,
                        "category": category,
                        "source_ids": record["source_ids"],
                        "group_id": record["group_id"],
                        "split": split,
                        "sequence_length": SEQUENCE_LENGTH,
                        "fps": sequence["fps"],
                        "total_video_frames": sequence[
                            "total_video_frames"
                        ],
                        "duration_seconds": sequence[
                            "duration_seconds"
                        ],
                    }
                )

        except (
            RuntimeError,
            ValueError,
            OSError,
            cv2.error,
        ) as error:
            failures.append(
                {
                    "video": record["path"],
                    "reason": str(error),
                }
            )

    successful = len(records) - len(failures)

    print("-" * 72)
    print(f"Split: {split.upper()}")
    print(f"Input Videos: {len(records)}")
    print(f"Successful Sequences: {successful}")
    print(f"Failed Sequences: {len(failures)}")
    print(f"Total Extracted Frames: {successful * SEQUENCE_LENGTH}")
    print(f"Category Distribution: {dict(category_counts)}")

    for failure in failures:
        print(
            f"FAILED: {failure['video']} "
            f"| {failure['reason']}"
        )

    if not smoke:
        save_manifest(
            SEQUENCE_MANIFESTS[split],
            results,
        )

        print(
            f"Manifest: {SEQUENCE_MANIFESTS[split].name}"
        )

    return successful, len(failures)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    print("DeepTrace AI - Video Sequence Preprocessing")
    print("=" * 72)
    print(
        f"Mode: {'Smoke Test' if args.smoke else 'Full Processing'}"
    )
    print(f"Sequence Length: {SEQUENCE_LENGTH}")
    print(f"Image Size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print("Sampling: Uniform Temporal Sampling")
    print("Face Detector: YuNet")
    print("Color Format: RGB")
    print("=" * 72)

    detector = YuNetFaceDetector()

    total_successful = 0
    total_failed = 0

    for split in ("train", "val", "test"):
        successful, failed = process_split(
            split,
            detector,
            args.smoke,
        )

        total_successful += successful
        total_failed += failed

    print("=" * 72)
    print("Video Sequence Preprocessing Summary")
    print("=" * 72)
    print(f"Successful Videos: {total_successful}")
    print(f"Failed Videos: {total_failed}")
    print(
        f"Total Extracted Frames: "
        f"{total_successful * SEQUENCE_LENGTH}"
    )
    print(
        f"Sequence Shape: "
        f"({SEQUENCE_LENGTH}, {IMAGE_SIZE}, {IMAGE_SIZE}, 3)"
    )

    if args.smoke:
        print("Smoke Test: No output files written.")
    else:
        print(f"Output Directory: {SEQUENCE_DIR}")

    if total_failed > 0:
        raise SystemExit(
            "Preprocessing requires review."
        )

    print("Video Sequence Preprocessing: PASSED")


if __name__ == "__main__":
    main()