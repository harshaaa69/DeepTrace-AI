from dataclasses import dataclass

import cv2
import numpy as np

from ml.image.config import ROOT, IMAGE_SIZE


YUNET_MODEL_PATH = (
    ROOT
    / "models"
    / "pretrained"
    / "face_detection_yunet_2026may.onnx"
)


@dataclass
class DetectedFace:
    face_id: int
    bounding_box: tuple[int, int, int, int]
    crop_box: tuple[int, int, int, int]
    detection_score: float
    image: np.ndarray


class YuNetFaceDetector:
    def __init__(
        self,
        score_threshold=0.80,
        nms_threshold=0.30,
        top_k=5000,
        input_size=320,
        margin=0.25,
    ):
        if not YUNET_MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"YuNet model not found: {YUNET_MODEL_PATH}"
            )

        self.input_size = input_size
        self.margin = margin

        self.detector = cv2.FaceDetectorYN.create(
            str(YUNET_MODEL_PATH),
            "",
            (input_size, input_size),
            score_threshold,
            nms_threshold,
            top_k,
        )

    def prepare_input(self, image):
        height, width = image.shape[:2]

        scale = min(
            self.input_size / width,
            self.input_size / height,
        )

        resized_width = max(
            1,
            int(width * scale),
        )

        resized_height = max(
            1,
            int(height * scale),
        )

        resized = cv2.resize(
            image,
            (resized_width, resized_height),
            interpolation=cv2.INTER_LINEAR,
        )

        canvas = np.zeros(
            (
                self.input_size,
                self.input_size,
                3,
            ),
            dtype=np.uint8,
        )

        canvas[
            :resized_height,
            :resized_width,
        ] = resized

        return canvas, scale

    def detect(self, image):
        if not isinstance(image, np.ndarray):
            raise TypeError(
                "Expected a NumPy image array."
            )

        if image.size == 0:
            raise ValueError(
                "Input image is empty."
            )

        if (
            image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
        ):
            raise ValueError(
                "Expected a uint8 BGR image with three channels."
            )

        height, width = image.shape[:2]

        prepared_image, scale = (
            self.prepare_input(image)
        )

        self.detector.setInputSize(
            (
                self.input_size,
                self.input_size,
            )
        )

        _, detections = self.detector.detect(
            prepared_image
        )

        if detections is None:
            return []

        detections = sorted(
            detections,
            key=lambda item: float(
                item[2] * item[3]
            ),
            reverse=True,
        )

        faces = []

        for detection in detections:
            x, y, w, h = (
                detection[:4] / scale
            )

            if w <= 0 or h <= 0:
                continue

            x1 = max(0, int(x))
            y1 = max(0, int(y))

            x2 = min(
                width,
                int(x + w),
            )

            y2 = min(
                height,
                int(y + h),
            )

            if x2 <= x1 or y2 <= y1:
                continue

            margin_x = w * self.margin
            margin_y = h * self.margin

            crop_x1 = max(
                0,
                int(x - margin_x),
            )

            crop_y1 = max(
                0,
                int(y - margin_y),
            )

            crop_x2 = min(
                width,
                int(x + w + margin_x),
            )

            crop_y2 = min(
                height,
                int(y + h + margin_y),
            )

            crop = image[
                crop_y1:crop_y2,
                crop_x1:crop_x2,
            ]

            if crop.size == 0:
                continue

            resized_face = cv2.resize(
                crop,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_LINEAR,
            )

            faces.append(
                DetectedFace(
                    face_id=len(faces) + 1,
                    bounding_box=(
                        x1,
                        y1,
                        x2,
                        y2,
                    ),
                    crop_box=(
                        crop_x1,
                        crop_y1,
                        crop_x2,
                        crop_y2,
                    ),
                    detection_score=float(
                        detection[-1]
                    ),
                    image=resized_face,
                )
            )

        return faces