import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]

MANIFESTS = ROOT / "datasets" / "manifests"
OUTPUT = ROOT / "datasets" / "processed" / "image"

MODEL_PATH = (
    ROOT
    / "models"
    / "pretrained"
    / "face_detection_yunet_2026may.onnx"
)

SPLITS = ["train", "val", "test"]

FRAMES_PER_VIDEO = 10
IMAGE_SIZE = 224
DETECTOR_SIZE = 320
FACE_MARGIN = 0.25
CONFIDENCE_THRESHOLD = 0.80


def create_face_detector():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"YuNet model not found: {MODEL_PATH}"
        )

    return cv2.FaceDetectorYN.create(
        str(MODEL_PATH),
        "",
        (DETECTOR_SIZE, DETECTOR_SIZE),
        CONFIDENCE_THRESHOLD,
        0.3,
        5000,
    )


def load_manifest(split):
    path = MANIFESTS / f"faceforensics_{split}.csv"

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def extract_face(frame, detector):
    original_height, original_width = frame.shape[:2]

    scale = min(
        DETECTOR_SIZE / original_width,
        DETECTOR_SIZE / original_height,
    )

    resized_width = max(
        1,
        int(round(original_width * scale)),
    )

    resized_height = max(
        1,
        int(round(original_height * scale)),
    )

    resized = cv2.resize(
        frame,
        (resized_width, resized_height),
    )

    detector_input = np.zeros(
        (DETECTOR_SIZE, DETECTOR_SIZE, 3),
        dtype=np.uint8,
    )

    detector_input[
        :resized_height,
        :resized_width,
    ] = resized

    _, faces = detector.detect(detector_input)

    if faces is None or len(faces) == 0:
        return None

    face = max(
        faces,
        key=lambda item: item[2] * item[3],
    )

    x, y, width, height = face[:4]

    scale_x = resized_width / original_width
    scale_y = resized_height / original_height

    x /= scale_x
    y /= scale_y
    width /= scale_x
    height /= scale_y

    if width <= 0 or height <= 0:
        return None

    margin_x = width * FACE_MARGIN
    margin_y = height * FACE_MARGIN

    x1 = max(
        0,
        int(x - margin_x),
    )

    y1 = max(
        0,
        int(y - margin_y),
    )

    x2 = min(
        original_width,
        int(x + width + margin_x),
    )

    y2 = min(
        original_height,
        int(y + height + margin_y),
    )

    cropped_face = frame[y1:y2, x1:x2]

    if cropped_face.size == 0:
        return None

    return cv2.resize(
        cropped_face,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR,
    )


def process_video(record, split, detector):
    video_path = ROOT / record["path"]

    label = int(record["label"])
    category = record["category"]

    class_name = "real" if label == 0 else "fake"

    output_dir = (
        OUTPUT
        / split
        / class_name
        / category
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    capture = cv2.VideoCapture(str(video_path))

    results = []
    statistics = Counter()

    try:
        if not capture.isOpened():
            statistics["unreadable_videos"] += 1
            return results, statistics

        frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = capture.get(cv2.CAP_PROP_FPS)

        if frame_count <= 0:
            statistics["unreadable_videos"] += 1
            return results, statistics

        frame_indices = np.unique(
            np.linspace(
                0,
                frame_count - 1,
                FRAMES_PER_VIDEO,
                dtype=int,
            )
        )

        for frame_index in frame_indices:
            statistics["attempted_frames"] += 1

            capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(frame_index),
            )

            success, frame = capture.read()

            if not success:
                statistics["unreadable_frames"] += 1
                continue

            face = extract_face(
                frame,
                detector,
            )

            if face is None:
                statistics["missing_faces"] += 1
                continue

            filename = (
                f"{video_path.stem}"
                f"_frame_{frame_index:06d}.png"
            )

            output_path = output_dir / filename

            saved = cv2.imwrite(
                str(output_path),
                face,
            )

            if not saved:
                statistics["write_failures"] += 1
                continue

            timestamp = (
                float(frame_index / fps)
                if fps > 0
                else ""
            )

            results.append(
                {
                    "path": output_path.relative_to(
                        ROOT
                    ).as_posix(),
                    "label": label,
                    "category": category,
                    "video_path": record["path"],
                    "frame_index": int(frame_index),
                    "timestamp": timestamp,
                    "source_ids": record["source_ids"],
                    "group_id": record["group_id"],
                    "split": split,
                }
            )

            statistics["saved_images"] += 1

    finally:
        capture.release()

    return results, statistics


def save_manifest(records, split):
    output_path = MANIFESTS / f"image_{split}.csv"

    fields = [
        "path",
        "label",
        "category",
        "video_path",
        "frame_index",
        "timestamp",
        "source_ids",
        "group_id",
        "split",
    ]

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(records)


def main():
    detector = create_face_detector()

    print("DeepTrace AI - Image Dataset Preparation")
    print("=" * 60)
    print("Face Detector: YuNet")
    print(f"OpenCV Version: {cv2.__version__}")
    print(f"Confidence Threshold: {CONFIDENCE_THRESHOLD}")
    print(f"Frames Per Video: {FRAMES_PER_VIDEO}")
    print("=" * 60)

    total_statistics = Counter()

    for split in SPLITS:
        records = load_manifest(split)

        image_records = []
        split_statistics = Counter()

        for record in tqdm(
            records,
            desc=f"Processing {split.upper()}",
        ):
            results, statistics = process_video(
                record,
                split,
                detector,
            )

            image_records.extend(results)
            split_statistics.update(statistics)

        save_manifest(image_records, split)

        labels = Counter(
            record["label"]
            for record in image_records
        )

        categories = Counter(
            record["category"]
            for record in image_records
        )

        attempted = split_statistics[
            "attempted_frames"
        ]

        saved = len(image_records)

        detection_rate = (
            saved / attempted * 100
            if attempted
            else 0
        )

        print("-" * 60)
        print(f"Split: {split.upper()}")
        print(f"Source Videos: {len(records)}")
        print(f"Attempted Frames: {attempted}")
        print(f"Saved Images: {saved}")
        print(f"Real Images: {labels[0]}")
        print(f"Fake Images: {labels[1]}")
        print(
            f"Missing Faces: "
            f"{split_statistics['missing_faces']}"
        )
        print(
            f"Unreadable Videos: "
            f"{split_statistics['unreadable_videos']}"
        )
        print(
            f"Unreadable Frames: "
            f"{split_statistics['unreadable_frames']}"
        )
        print(
            f"Write Failures: "
            f"{split_statistics['write_failures']}"
        )
        print(f"Extraction Rate: {detection_rate:.2f}%")

        for category, count in sorted(
            categories.items()
        ):
            print(f"{category}: {count}")

        total_statistics.update(split_statistics)

    print("=" * 60)
    print(
        f"Total Attempted Frames: "
        f"{total_statistics['attempted_frames']}"
    )
    print(
        f"Total Saved Images: "
        f"{total_statistics['saved_images']}"
    )
    print(
        f"Total Missing Faces: "
        f"{total_statistics['missing_faces']}"
    )
    print("Image Dataset Preparation: COMPLETED")


if __name__ == "__main__":
    main()