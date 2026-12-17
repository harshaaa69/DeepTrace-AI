import csv

import cv2
import numpy as np

from ml.image.config import (
    ROOT,
    REPORT_DIR,
    IMAGE_SIZE,
)

from ml.utils.face_detector import (
    YuNetFaceDetector,
)


def load_original_frame():
    manifest_path = (
        ROOT
        / "datasets"
        / "manifests"
        / "faceforensics_val.csv"
    )

    with manifest_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        records = list(
            csv.DictReader(file)
        )

    original_record = next(
        record
        for record in records
        if record["category"] == "Original"
    )

    video_path = (
        ROOT / original_record["path"]
    )

    capture = cv2.VideoCapture(
        str(video_path)
    )

    try:
        success, frame = capture.read()

        if not success or frame is None:
            raise RuntimeError(
                "Unable to decode original video frame."
            )

        return frame

    finally:
        capture.release()


def verify_faces(image, faces):
    height, width = image.shape[:2]

    for face in faces:
        assert face.image.shape == (
            IMAGE_SIZE,
            IMAGE_SIZE,
            3,
        )

        x1, y1, x2, y2 = face.bounding_box

        assert 0 <= x1 < x2 <= width
        assert 0 <= y1 < y2 <= height

        x1, y1, x2, y2 = face.crop_box

        assert 0 <= x1 < x2 <= width
        assert 0 <= y1 < y2 <= height

        assert 0 <= face.detection_score <= 1


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(
            f"Unable to save image: {path}"
        )


def save_detection_results(
    image,
    faces,
    output_dir,
    prefix,
):
    annotated = image.copy()

    for face in faces:
        x1, y1, x2, y2 = face.bounding_box

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        label = (
            f"Face {face.face_id}: "
            f"{face.detection_score:.2f}"
        )

        cv2.putText(
            annotated,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

        save_image(
            output_dir
            / f"{prefix}_face_{face.face_id}.png",
            face.image,
        )

    save_image(
        output_dir / f"{prefix}_detections.png",
        annotated,
    )


def main():
    print("DeepTrace AI - Face Detector Verification")
    print("=" * 72)

    detector = YuNetFaceDetector()

    output_dir = (
        REPORT_DIR / "face_detector_verification"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame = load_original_frame()

    height, width = frame.shape[:2]

    print(
        f"Original Frame Resolution: "
        f"{width}x{height}"
    )

    print("-" * 72)
    print("Test 1: Original Image Detection")

    single_faces = detector.detect(frame)

    assert len(single_faces) >= 1

    verify_faces(
        frame,
        single_faces,
    )

    save_detection_results(
        frame,
        single_faces,
        output_dir,
        "single",
    )

    print(f"Detected Faces: {len(single_faces)}")
    print("Original Image Detection: PASSED")

    print("-" * 72)
    print("Test 2: Multiple Face Detection")

    face_image = single_faces[0].image

    multiple_image = np.full(
        (320, 640, 3),
        128,
        dtype=np.uint8,
    )

    multiple_image[48:272, 48:272] = face_image

    multiple_image[48:272, 368:592] = face_image

    multiple_faces = detector.detect(
        multiple_image
    )

    assert len(multiple_faces) == 2

    verify_faces(
        multiple_image,
        multiple_faces,
    )

    save_detection_results(
        multiple_image,
        multiple_faces,
        output_dir,
        "multiple",
    )

    print(
        f"Detected Faces: {len(multiple_faces)}"
    )

    print("Multiple Face Detection: PASSED")

    print("-" * 72)
    print("Test 3: No Face Detection")

    blank_image = np.zeros(
        (480, 640, 3),
        dtype=np.uint8,
    )

    no_faces = detector.detect(
        blank_image
    )

    assert len(no_faces) == 0

    print(f"Detected Faces: {len(no_faces)}")
    print("No Face Detection: PASSED")

    print("-" * 72)
    print("Test 4: Invalid Image Handling")

    invalid_image = np.empty(
        (0, 0, 3),
        dtype=np.uint8,
    )

    try:
        detector.detect(invalid_image)

    except ValueError:
        print("Invalid Image Handling: PASSED")

    else:
        raise RuntimeError(
            "Invalid image was not rejected."
        )

    print("=" * 72)
    print(f"Output Directory: {output_dir}")
    print("Face Detector Verification: PASSED")


if __name__ == "__main__":
    main()