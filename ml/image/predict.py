import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch

from PIL import Image, ImageOps

from ml.image.config import (
    BEST_MODEL_PATH,
    REPORT_DIR,
    CLASS_NAMES,
)

from ml.image.model import create_model
from ml.image.transforms import get_eval_transforms

from ml.utils.device import get_device
from ml.utils.face_detector import YuNetFaceDetector

from ml.explainability.scorecam import ImageScoreCAM


class ImagePredictor:
    def __init__(self, device=None):
        self.device = (
            device
            if device is not None
            else get_device()
        )

        self.checkpoint = torch.load(
            BEST_MODEL_PATH,
            map_location="cpu",
            weights_only=True,
        )

        self.checkpoint_epoch = int(
            self.checkpoint["epoch"]
        )

        self.threshold = self.load_threshold()

        self.model = create_model(
            pretrained=False
        )

        self.model.load_state_dict(
            self.checkpoint["model_state_dict"]
        )

        self.model = self.model.to(self.device)
        self.model.eval()

        self.detector = YuNetFaceDetector()

        self.transform = get_eval_transforms()

        self.explainer = ImageScoreCAM(
            model=self.model,
            device=self.device,
            batch_size=16,
        )

    def load_threshold(self):
        threshold_path = (
            REPORT_DIR / "threshold_config.json"
        )

        if not threshold_path.is_file():
            raise FileNotFoundError(
                "Threshold configuration not found."
            )

        with threshold_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            configuration = json.load(file)

        if (
            configuration["checkpoint_epoch"]
            != self.checkpoint_epoch
        ):
            raise RuntimeError(
                "Threshold and checkpoint mismatch."
            )

        if configuration["dataset_split"] != "validation":
            raise RuntimeError(
                "Invalid threshold selection dataset."
            )

        threshold = float(
            configuration["optimal_threshold"]
        )

        if not math.isfinite(threshold):
            raise ValueError(
                "Threshold must be finite."
            )

        if not 0 <= threshold <= 1:
            raise ValueError(
                "Invalid classification threshold."
            )

        return threshold

    def load_image(self, image_path):
        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        try:
            with Image.open(image_path) as source:
                image = (
                    ImageOps.exif_transpose(source)
                    .convert("RGB")
                )

                image.load()

        except (
            OSError,
            ValueError,
            Image.DecompressionBombError,
        ) as error:
            raise ValueError(
                f"Unable to decode image: {image_path.name}"
            ) from error

        if image.width == 0 or image.height == 0:
            raise ValueError(
                "Image dimensions are invalid."
            )

        return image

    def synchronize_device(self):
        if self.device.type == "mps":
            torch.mps.synchronize()

        elif self.device.type == "cuda":
            torch.cuda.synchronize()

    def predict_face(self, face_image):
        transformed_image = self.transform(
            face_image
        )

        if not isinstance(
            transformed_image,
            torch.Tensor,
        ):
            raise TypeError(
                "Expected a PyTorch tensor."
            )

        input_tensor = (
            transformed_image
            .unsqueeze(0)
            .to(self.device)
        )

        self.synchronize_device()

        start_time = time.perf_counter()

        with torch.inference_mode():
            logit = self.model(input_tensor)

            fake_score = float(
                torch.sigmoid(logit).item()
            )

        self.synchronize_device()

        elapsed = (
            time.perf_counter() - start_time
        )

        if not math.isfinite(fake_score):
            raise RuntimeError(
                "Model returned an invalid score."
            )

        prediction = int(
            fake_score >= self.threshold
        )

        return {
            "predicted_class": prediction,
            "prediction": CLASS_NAMES[prediction],
            "fake_score": fake_score,
            "real_score": 1.0 - fake_score,
            "inference_seconds": elapsed,
        }

    def map_heatmap(
        self,
        activation_map,
        crop_box,
        full_activation,
    ):
        x1, y1, x2, y2 = crop_box

        width = x2 - x1
        height = y2 - y1

        resized_activation = cv2.resize(
            activation_map,
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )

        resized_activation = np.clip(
            resized_activation,
            0.0,
            1.0,
        )

        current_region = full_activation[
            y1:y2,
            x1:x2,
        ]

        full_activation[
            y1:y2,
            x1:x2,
        ] = np.maximum(
            current_region,
            resized_activation,
        )

    def create_full_overlay(
        self,
        image,
        activation_map,
    ):
        heatmap_uint8 = np.asarray(np.clip(activation_map * 255, 0, 255), dtype=np.uint8)

        colored_heatmap = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET,
        )

        colored_heatmap = cv2.cvtColor(
            colored_heatmap,
            cv2.COLOR_BGR2RGB,
        )

        alpha = (
            activation_map[..., None] * 0.6
        )

        overlay = (
            image.astype(np.float32)
            * (1.0 - alpha)
            + colored_heatmap.astype(np.float32)
            * alpha
        )

        return Image.fromarray(
            np.uint8(
                np.clip(
                    overlay,
                    0,
                    255,
                )
            )
        )

    def annotate_face(
        self,
        image,
        face,
        prediction,
    ):
        x1, y1, x2, y2 = (
            face.bounding_box
        )

        color = (
            (0, 0, 255)
            if prediction["predicted_class"] == 1
            else (0, 200, 0)
        )

        thickness = max(
            2,
            min(image.shape[:2]) // 350,
        )

        font_scale = max(
            0.5,
            min(image.shape[:2]) / 1000,
        )

        cv2.rectangle(
            image,
            (x1, y1),
            (x2 - 1, y2 - 1),
            color,
            thickness,
        )

        label = (
            f"Face {face.face_id}: "
            f"{prediction['prediction']}"
        )

        score_label = (
            f"Fake score: "
            f"{prediction['fake_score'] * 100:.2f}%"
        )

        font = cv2.FONT_HERSHEY_SIMPLEX

        text_size, _ = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness,
        )

        line_height = (
            text_size[1] + 12
        )

        text_y = max(
            line_height,
            y1 - line_height - 5,
        )

        cv2.putText(
            image,
            label,
            (x1, text_y),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

        cv2.putText(
            image,
            score_label,
            (x1, text_y + line_height),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    def analyze(
        self,
        image_path,
        generate_explanation=True,
    ):
        total_start = time.perf_counter()

        image_path = Path(image_path)

        original_image = self.load_image(
            image_path
        )

        analysis_id = uuid4().hex

        output_dir = (
            REPORT_DIR
            / "predictions"
            / analysis_id
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        original_image.save(
            output_dir / "original.png"
        )

        with image_path.open("rb") as file:
            source_hash = hashlib.file_digest(
                file,
                "sha256",
            ).hexdigest()

        rgb_image = np.array(
            original_image,
            dtype=np.uint8,
        )

        bgr_image = cv2.cvtColor(
            rgb_image,
            cv2.COLOR_RGB2BGR,
        )

        detection_start = time.perf_counter()

        faces = self.detector.detect(
            bgr_image
        )

        detection_time = (
            time.perf_counter()
            - detection_start
        )

        height, width = rgb_image.shape[:2]

        result = {
            "analysis_id": analysis_id,
            "source_filename": image_path.name,
            "source_sha256": source_hash,
            "architecture": "EfficientNet-B0",
            "face_detector": "YuNet",
            "checkpoint_epoch": self.checkpoint_epoch,
            "device": str(self.device),
            "threshold": self.threshold,
            "image_width": width,
            "image_height": height,
            "detected_faces": len(faces),
            "face_detection_seconds": detection_time,
            "status": "completed",
            "overall_prediction": None,
            "aggregation_rule": "any_detected_face_fake",
            "faces": [],
            "explanation_method": (
                "Score-CAM"
                if generate_explanation
                else None
            ),
            "explanation_scope": (
                "Predicted class activation, not manipulation localization."
                if generate_explanation
                else None
            ),
            "artifacts": {
                "original": "original.png",
            },
        }

        if not faces:
            result["status"] = "no_face_detected"
            result["overall_prediction"] = "Inconclusive"

            result["message"] = (
                "No detectable face was found. "
                "Image authenticity cannot be assessed."
            )

            result["total_processing_seconds"] = (
                time.perf_counter() - total_start
            )

            self.save_result(
                result,
                output_dir,
            )

            return result, output_dir

        annotated_image = bgr_image.copy()

        full_activation = np.zeros(
            (height, width),
            dtype=np.float32,
        )

        fake_count = 0

        for face in faces:
            face_rgb = cv2.cvtColor(
                face.image,
                cv2.COLOR_BGR2RGB,
            )

            face_image = Image.fromarray(
                face_rgb
            )

            prediction = self.predict_face(
                face_image
            )

            fake_count += int(
                prediction["predicted_class"] == 1
            )

            face_dir = (
                output_dir
                / f"face_{face.face_id}"
            )

            face_dir.mkdir(
                parents=True,
                exist_ok=False,
            )

            face_image.save(
                face_dir / "crop.png"
            )

            face_result = {
                "face_id": face.face_id,
                "bounding_box": list(
                    face.bounding_box
                ),
                "crop_box": list(
                    face.crop_box
                ),
                "face_detection_score": face.detection_score,
                **prediction,
                "artifacts": {
                    "crop": (
                        f"face_{face.face_id}/crop.png"
                    ),
                },
            }

            if generate_explanation:
                explanation_start = (
                    time.perf_counter()
                )

                explanation = self.explainer.generate(
                    image=face_image,
                    target_class=prediction[
                        "predicted_class"
                    ],
                )

                self.synchronize_device()

                explanation_time = (
                    time.perf_counter()
                    - explanation_start
                )

                explanation["heatmap"].save(
                    face_dir / "heatmap.png"
                )

                explanation["overlay"].save(
                    face_dir / "overlay.png"
                )

                activation_map = explanation[
                    "activation_map"
                ]

                self.map_heatmap(
                    activation_map,
                    face.crop_box,
                    full_activation,
                )

                face_result["explanation"] = {
                    "method": "Score-CAM",
                    "target_class": prediction[
                        "prediction"
                    ],
                    "processing_seconds": explanation_time,
                    "activation_min": float(
                        activation_map.min()
                    ),
                    "activation_max": float(
                        activation_map.max()
                    ),
                    "uniform_activation": bool(
                        np.ptp(activation_map) <= 1e-8
                    ),
                }

                face_result["artifacts"].update(
                    {
                        "heatmap": (
                            f"face_{face.face_id}/heatmap.png"
                        ),
                        "overlay": (
                            f"face_{face.face_id}/overlay.png"
                        ),
                    }
                )

            self.annotate_face(
                annotated_image,
                face,
                prediction,
            )

            result["faces"].append(
                face_result
            )

        annotated_rgb = cv2.cvtColor(
            annotated_image,
            cv2.COLOR_BGR2RGB,
        )

        Image.fromarray(
            annotated_rgb
        ).save(
            output_dir / "annotated.png"
        )

        result["artifacts"]["annotated"] = (
            "annotated.png"
        )

        if generate_explanation:
            Image.fromarray(
                np.uint8(
                    full_activation * 255
                )
            ).save(
                output_dir / "full_heatmap.png"
            )

            full_overlay = (
                self.create_full_overlay(
                    rgb_image,
                    full_activation,
                )
            )

            full_overlay.save(
                output_dir / "full_overlay.png"
            )

            result["artifacts"].update(
                {
                    "full_heatmap": "full_heatmap.png",
                    "full_overlay": "full_overlay.png",
                }
            )

        result["fake_faces"] = fake_count

        result["real_faces"] = (
            len(faces) - fake_count
        )

        result["overall_prediction"] = (
            "Potentially Manipulated"
            if fake_count > 0
            else "No Manipulation Detected"
        )

        result["message"] = (
            "Image-level result is a heuristic "
            "based on detected facial predictions. "
            "It is not proof of media authenticity."
        )

        result["total_processing_seconds"] = (
            time.perf_counter() - total_start
        )

        self.save_result(
            result,
            output_dir,
        )

        return result, output_dir

    def save_result(self, result, output_dir):
        with (
            output_dir / "result.json"
        ).open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                result,
                file,
                indent=4,
                allow_nan=False,
            )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--no-explanation",
        action="store_true",
    )

    args = parser.parse_args()

    device = (
        get_device()
        if args.device == "auto"
        else torch.device(args.device)
    )

    if (
        device.type == "mps"
        and not torch.backends.mps.is_available()
    ):
        parser.error(
            "MPS is not available."
        )

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        parser.error(
            "CUDA is not available."
        )

    print("DeepTrace AI - Image Forensic Analysis")
    print("=" * 72)

    predictor = ImagePredictor(
        device=device
    )

    print("Architecture: EfficientNet-B0")
    print("Face Detector: YuNet")
    print(f"Device: {device}")
    print(
        f"Checkpoint Epoch: "
        f"{predictor.checkpoint_epoch}"
    )
    print(
        f"Classification Threshold: "
        f"{predictor.threshold:.6f}"
    )
    print(f"Input Image: {args.image.name}")
    print("=" * 72)

    try:
        result, output_dir = predictor.analyze(
            image_path=args.image,
            generate_explanation=(
                not args.no_explanation
            ),
        )

    except (
        FileNotFoundError,
        ValueError,
    ) as error:
        parser.exit(
            1,
            f"Image analysis failed: {error}\n",
        )

    print("=" * 72)
    print("Image Analysis Results")
    print("=" * 72)

    print(
        f"Image Resolution: "
        f"{result['image_width']}x"
        f"{result['image_height']}"
    )

    print(
        f"Detected Faces: "
        f"{result['detected_faces']}"
    )

    for face in result["faces"]:
        print("-" * 72)

        print(
            f"Face ID: {face['face_id']}"
        )

        print(
            f"Prediction: {face['prediction']}"
        )

        print(
            f"Fake Score: "
            f"{face['fake_score'] * 100:.4f}%"
        )

        print(
            f"Real Score: "
            f"{face['real_score'] * 100:.4f}%"
        )

        print(
            f"Face Detection Score: "
            f"{face['face_detection_score']:.6f}"
        )

        print(
            f"Inference Time: "
            f"{face['inference_seconds']:.4f}s"
        )

        if "explanation" in face:
            print(
                f"Score-CAM Time: "
                f"{face['explanation']['processing_seconds']:.4f}s"
            )

    print("=" * 72)

    print(
        f"Overall Result: "
        f"{result['overall_prediction']}"
    )

    print(
        f"Total Processing Time: "
        f"{result['total_processing_seconds']:.4f}s"
    )

    print(f"Output Directory: {output_dir}")
    print(f"Message: {result['message']}")
    print("Image Analysis: COMPLETED")


if __name__ == "__main__":
    main()