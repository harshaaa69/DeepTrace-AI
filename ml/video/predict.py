import argparse
import hashlib
import json
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch

from PIL import Image

from ml.image.config import (
    REPORT_DIR as IMAGE_REPORT_DIR,
)

from ml.video.config import (
    BEST_MODEL_PATH,
    REPORT_DIR,
    SEQUENCE_LENGTH,
    FEATURE_DIM,
    HIDDEN_SIZE,
    NUM_LSTM_LAYERS,
    DROPOUT,
)

from ml.video.model import create_model
from ml.video.spatial_encoder import VideoSpatialEncoder
from ml.video.frame_scoring import summarize_frame_scores

from ml.video.explainability import (
    VideoScoreCAM,
    save_score_timeline,
)

from ml.data.extract_video_sequences import extract_sequence

from ml.utils.face_detector import YuNetFaceDetector
from ml.utils.device import get_device


class SingleFaceDetector:
    def __init__(self):
        self.detector = YuNetFaceDetector()

    def detect(self, frame):
        faces = self.detector.detect(frame)

        if len(faces) > 1:
            raise RuntimeError(
                "Multiple faces detected in a sampled frame. "
                "The current video model supports single-subject analysis."
            )

        return faces


class VideoPredictor:
    def __init__(self, device=None):
        self.device = (
            device
            if device is not None
            else get_device()
        )

        self.encoder = VideoSpatialEncoder(
            device=self.device
        )

        if not BEST_MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Video checkpoint not found: {BEST_MODEL_PATH}"
            )

        self.checkpoint_hash = self.get_file_hash(
            BEST_MODEL_PATH
        )

        checkpoint = torch.load(
            BEST_MODEL_PATH,
            map_location="cpu",
            weights_only=True,
        )

        self.checkpoint_epoch = int(
            checkpoint["epoch"]
        )

        self.verify_checkpoint(
            checkpoint
        )

        self.model = create_model()

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model = self.model.to(
            self.device
        )

        self.model.eval()

        self.frame_threshold = (
            self.load_image_threshold()
        )

        (
            self.video_threshold,
            self.baseline_threshold,
        ) = self.load_video_thresholds()

        self.detector = SingleFaceDetector()

    @staticmethod
    def get_file_hash(path):
        with Path(path).open("rb") as file:
            return hashlib.file_digest(
                file,
                "sha256",
            ).hexdigest()

    @staticmethod
    def load_json(path):
        with Path(path).open(
            "r",
            encoding="utf-8",
        ) as file:
            return json.load(file)

    @staticmethod
    def validate_threshold(value):
        threshold = float(value)

        if not np.isfinite(threshold):
            raise ValueError(
                "Non-finite classification threshold."
            )

        if not 0 <= threshold <= 1:
            raise ValueError(
                "Classification threshold outside valid range."
            )

        return threshold

    def verify_checkpoint(self, checkpoint):
        expected_configuration = {
            "sequence_length": SEQUENCE_LENGTH,
            "feature_dim": FEATURE_DIM,
            "hidden_size": HIDDEN_SIZE,
            "num_lstm_layers": NUM_LSTM_LAYERS,
            "dropout": DROPOUT,
        }

        for key, expected in expected_configuration.items():
            if checkpoint[key] != expected:
                raise RuntimeError(
                    f"Video checkpoint configuration mismatch: {key}"
                )

        if (
            checkpoint["encoder_checkpoint_sha256"]
            != self.encoder.checkpoint_hash
        ):
            raise RuntimeError(
                "Spatial encoder checkpoint hash mismatch."
            )

    def load_image_threshold(self):
        configuration = self.load_json(
            IMAGE_REPORT_DIR / "threshold_config.json"
        )

        if configuration["dataset_split"] != "validation":
            raise RuntimeError(
                "Invalid image threshold dataset."
            )

        if (
            configuration["checkpoint_epoch"]
            != self.encoder.checkpoint_epoch
        ):
            raise RuntimeError(
                "Image threshold checkpoint mismatch."
            )

        return self.validate_threshold(
            configuration["optimal_threshold"]
        )

    def load_video_thresholds(self):
        configuration = self.load_json(
            REPORT_DIR / "threshold_config.json"
        )

        if configuration["dataset_split"] != "validation":
            raise RuntimeError(
                "Invalid video threshold dataset."
            )

        if (
            configuration["checkpoint_epoch"]
            != self.checkpoint_epoch
        ):
            raise RuntimeError(
                "Video threshold checkpoint epoch mismatch."
            )

        if (
            configuration["checkpoint_sha256"]
            != self.checkpoint_hash
        ):
            raise RuntimeError(
                "Video threshold checkpoint hash mismatch."
            )

        if (
            configuration["encoder_checkpoint_sha256"]
            != self.encoder.checkpoint_hash
        ):
            raise RuntimeError(
                "Video threshold encoder mismatch."
            )

        video_threshold = self.validate_threshold(
            configuration[
                "temporal_classifier"
            ]["optimal_threshold"]
        )

        baseline_threshold = self.validate_threshold(
            configuration[
                "spatial_baseline"
            ]["optimal_threshold"]
        )

        return video_threshold, baseline_threshold

    def synchronize_device(self):
        if self.device.type == "mps":
            torch.mps.synchronize()

        elif self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def validate_video(self, video_path):
        if not video_path.is_file():
            raise FileNotFoundError(
                f"Video not found: {video_path}"
            )

        if video_path.stat().st_size == 0:
            raise ValueError(
                "Video file is empty."
            )

        capture = cv2.VideoCapture(
            str(video_path)
        )

        try:
            if not capture.isOpened():
                raise ValueError(
                    "Invalid or unsupported video file."
                )

            success, frame = capture.read()

            if not success or frame is None:
                raise ValueError(
                    "Unable to decode video."
                )

        finally:
            capture.release()

    def predict_sequence(self, features):
        if features.shape != (
            SEQUENCE_LENGTH,
            FEATURE_DIM,
        ):
            raise ValueError(
                "Invalid spatial feature sequence."
            )

        if not np.isfinite(features).all():
            raise ValueError(
                "Non-finite spatial feature values."
            )

        tensor = torch.from_numpy(
            features
        ).unsqueeze(0).to(
            self.device
        )

        self.model.eval()

        self.synchronize_device()

        start_time = time.perf_counter()

        with torch.inference_mode():
            logits = self.model(tensor)

            fake_score = float(
                torch.sigmoid(logits).item()
            )

        self.synchronize_device()

        elapsed = (
            time.perf_counter() - start_time
        )

        if not np.isfinite(fake_score):
            raise RuntimeError(
                "Non-finite video prediction score."
            )

        predicted_class = int(
            fake_score >= self.video_threshold
        )

        return {
            "predicted_class": predicted_class,
            "prediction": (
                "Fake"
                if predicted_class == 1
                else "Real"
            ),
            "fake_score": fake_score,
            "real_score": 1.0 - fake_score,
            "threshold": self.video_threshold,
            "inference_seconds": elapsed,
        }

    def save_selected_frames(
        self,
        sequence,
        summary,
        output_dir,
    ):
        selected_dir = (
            output_dir / "selected_frames"
        )

        selected_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        records = []

        for record in summary["selected_frames"]:
            position = record[
                "sequence_position"
            ]

            frame_index = record[
                "frame_index"
            ]

            filename = (
                f"frame_{frame_index:06d}.png"
            )

            path = selected_dir / filename

            face = Image.fromarray(
                sequence["frames"][position]
            )

            face.save(path)

            records.append(
                {
                    **record,
                    "bounding_box": [
                        int(value)
                        for value in sequence[
                            "bounding_boxes"
                        ][position]
                    ],
                    "crop_box": [
                        int(value)
                        for value in sequence[
                            "crop_boxes"
                        ][position]
                    ],
                    "detection_score": float(
                        sequence[
                            "detection_scores"
                        ][position]
                    ),
                    "face_artifact": (
                        path.relative_to(output_dir)
                        .as_posix()
                    ),
                }
            )

        return records

    @staticmethod
    def save_result(result, output_dir):
        output_path = (
            output_dir / "result.json"
        )

        temporary_path = (
            output_dir / "result.tmp"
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
            output_path
        )

    def analyze(
        self,
        video_path,
        generate_explanation=False,
        top_k=3,
    ):
        start_time = time.perf_counter()

        video_path = Path(
            video_path
        ).resolve()

        self.validate_video(
            video_path
        )

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or not 1 <= top_k <= 3
        ):
            raise ValueError(
                "Selected explanation count must be between 1 and 3."
            )

        analysis_id = uuid.uuid4().hex

        output_dir = (
            REPORT_DIR
            / "predictions"
            / analysis_id
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        result = {
            "analysis_id": analysis_id,
            "source_filename": video_path.name,
            "source_sha256": self.get_file_hash(
                video_path
            ),
            "media_type": "video",
            "source_size_bytes": (
                video_path.stat().st_size
            ),
            "architecture": (
                "EfficientNet-B0 + BiLSTM"
            ),
            "face_detector": "YuNet",
            "image_checkpoint_epoch": (
                self.encoder.checkpoint_epoch
            ),
            "video_checkpoint_epoch": (
                self.checkpoint_epoch
            ),
            "encoder_checkpoint_sha256": (
                self.encoder.checkpoint_hash
            ),
            "video_checkpoint_sha256": (
                self.checkpoint_hash
            ),
            "device": str(self.device),
            "analysis_mode": (
                "detailed"
                if generate_explanation
                else "quick"
            ),
            "thresholds": {
                "video": self.video_threshold,
                "frame": self.frame_threshold,
                "spatial_baseline": (
                    self.baseline_threshold
                ),
            },
            "status": "processing",
            "overall_prediction": None,
            "video_classification": None,
            "spatial_baseline": None,
            "frame_analysis": None,
            "selected_frames": [],
            "explanations": [],
            "explanation_status": (
                "pending"
                if generate_explanation
                else "not_requested"
            ),
            "artifacts": {
                "result": "result.json",
            },
            "limitations": [
                "Classification scores are not calibrated probabilities.",
                "Only 32 sampled frames are analyzed.",
                "Short-lived manipulations between sampled frames may be missed.",
                "Single-subject analysis only.",
                "Persistent facial identity tracking is not implemented.",
                "Timestamps are estimated using frame indices and reported FPS.",
                "Frame scores do not establish manipulation localization.",
                "Score-CAM explains the frame classifier, not the BiLSTM decision.",
                "Results do not establish definitive media authenticity.",
            ],
        }

        preprocessing_start = (
            time.perf_counter()
        )

        try:
            sequence = extract_sequence(
                video_path,
                self.detector,
            )

        except (
            RuntimeError,
            ValueError,
            cv2.error,
        ) as error:
            result["status"] = "inconclusive"

            result["overall_prediction"] = (
                "Inconclusive"
            )

            result["message"] = str(error)

            result["explanation_status"] = (
                "unavailable"
            )

            result["preprocessing_seconds"] = (
                time.perf_counter()
                - preprocessing_start
            )

            result["total_processing_seconds"] = (
                time.perf_counter()
                - start_time
            )

            self.save_result(
                result,
                output_dir,
            )

            return result

        result["preprocessing_seconds"] = (
            time.perf_counter()
            - preprocessing_start
        )

        result["video_metadata"] = {
            "fps": float(sequence["fps"]),
            "total_video_frames": int(
                sequence["total_video_frames"]
            ),
            "duration_seconds": float(
                sequence["duration_seconds"]
            ),
            "sampled_frames": len(
                sequence["frames"]
            ),
            "sampling_method": (
                "Uniform Temporal Sampling"
            ),
        }

        encoding_start = time.perf_counter()

        encoded = self.encoder.encode(
            sequence["frames"],
            batch_size=32,
        )

        self.synchronize_device()

        result["spatial_encoding_seconds"] = (
            time.perf_counter()
            - encoding_start
        )

        classification = self.predict_sequence(
            encoded["features"]
        )

        result["video_classification"] = (
            classification
        )

        result["overall_prediction"] = (
            "Potentially Manipulated"
            if classification["predicted_class"] == 1
            else "No Manipulation Detected"
        )

        baseline_score = float(
            np.mean(
                encoded["frame_fake_scores"]
            )
        )

        result["spatial_baseline"] = {
            "method": (
                "Mean EfficientNet-B0 Frame Score"
            ),
            "fake_score": baseline_score,
            "real_score": 1.0 - baseline_score,
            "threshold": self.baseline_threshold,
            "prediction": (
                "Fake"
                if baseline_score >= self.baseline_threshold
                else "Real"
            ),
        }

        summary = summarize_frame_scores(
            encoded["frame_fake_scores"],
            sequence["frame_indices"],
            sequence["timestamps"],
            self.frame_threshold,
            top_k=top_k,
        )

        result["frame_analysis"] = summary

        result["selected_frames"] = (
            self.save_selected_frames(
                sequence,
                summary,
                output_dir,
            )
        )

        timeline_path = save_score_timeline(
            summary,
            output_dir / "score_timeline.png",
        )

        result["artifacts"]["timeline"] = (
            timeline_path.relative_to(output_dir)
            .as_posix()
        )

        if generate_explanation:
            explanation_start = (
                time.perf_counter()
            )

            try:
                explainer = VideoScoreCAM(
                    self.encoder,
                    batch_size=16,
                )

                explanations = explainer.explain(
                    video_path=video_path,
                    frames=sequence["frames"],
                    bounding_boxes=sequence[
                        "bounding_boxes"
                    ],
                    crop_boxes=sequence[
                        "crop_boxes"
                    ],
                    selected_frames=summary[
                        "selected_frames"
                    ],
                    output_dir=(
                        output_dir / "explanations"
                    ),
                )

                for explanation in explanations:
                    explanation["artifacts"] = {
                        key: (
                            Path("explanations")
                            / relative_path
                        ).as_posix()
                        for key, relative_path in (
                            explanation["artifacts"].items()
                        )
                    }

                result["explanations"] = explanations

                result["explanation_status"] = (
                    "completed"
                )

            except Exception as error:
                result["explanation_status"] = (
                    "failed"
                )

                result["explanation_error"] = (
                    str(error)
                )

            result["explanation_seconds"] = (
                time.perf_counter()
                - explanation_start
            )

        result["status"] = "completed"

        result["message"] = (
            "Video analysis completed."
            if result["explanation_status"] != "failed"
            else "Video classification completed, but explanation generation failed."
        )

        result["total_processing_seconds"] = (
            time.perf_counter() - start_time
        )

        self.save_result(
            result,
            output_dir,
        )

        return result


def resolve_device(name):
    if name == "auto":
        return get_device()

    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError(
                "MPS is not available."
            )

    elif name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available."
            )

    return torch.device(name)


def print_result(result):
    print("=" * 72)
    print("Video Analysis Summary")
    print("=" * 72)

    print(
        f"Analysis ID: "
        f"{result['analysis_id']}"
    )

    print(
        f"Source: "
        f"{result['source_filename']}"
    )

    print(
        f"SHA-256: "
        f"{result['source_sha256']}"
    )

    print(
        f"Mode: "
        f"{result['analysis_mode']}"
    )

    print(
        f"Device: "
        f"{result['device']}"
    )

    print(
        f"Status: "
        f"{result['status']}"
    )

    print(
        f"Overall Prediction: "
        f"{result['overall_prediction']}"
    )

    if result["video_classification"] is not None:
        classification = result[
            "video_classification"
        ]

        frame_analysis = result[
            "frame_analysis"
        ]

        metadata = result[
            "video_metadata"
        ]

        print(
            f"Video Duration: "
            f"{metadata['duration_seconds']:.3f}s"
        )

        print(
            f"Video FPS: "
            f"{metadata['fps']:.3f}"
        )

        print(
            f"Total Video Frames: "
            f"{metadata['total_video_frames']}"
        )

        print(
            f"Sampled Frames: "
            f"{metadata['sampled_frames']}"
        )

        print(
            f"Video Fake Score: "
            f"{classification['fake_score']:.6f}"
        )

        print(
            f"Video Real Score: "
            f"{classification['real_score']:.6f}"
        )

        print(
            f"Video Threshold: "
            f"{classification['threshold']:.6f}"
        )

        print(
            f"Spatial Baseline Score: "
            f"{result['spatial_baseline']['fake_score']:.6f}"
        )

        print(
            f"Spatial Baseline Prediction: "
            f"{result['spatial_baseline']['prediction']}"
        )

        print(
            f"Above-Threshold Frames: "
            f"{frame_analysis['suspicious_frames']}/"
            f"{frame_analysis['sampled_frames']}"
        )

        print("-" * 72)
        print("Selected Frames")

        for frame in result["selected_frames"]:
            print(
                f"Rank {frame['rank']} "
                f"| Frame {frame['frame_index']} "
                f"| Time {frame['timestamp_seconds']:.3f}s "
                f"| Fake Score {frame['fake_score']:.6f} "
                f"| {frame['prediction']}"
            )

    print("-" * 72)

    print(
        f"Explanation Status: "
        f"{result['explanation_status']}"
    )

    print(
        f"Generated Explanations: "
        f"{len(result['explanations'])}"
    )

    if "explanation_error" in result:
        print(
            f"Explanation Error: "
            f"{result['explanation_error']}"
        )

    print(
        f"Total Processing Duration: "
        f"{result['total_processing_seconds']:.3f}s"
    )

    print(
        f"Message: "
        f"{result['message']}"
    )

    output_dir = (
        REPORT_DIR
        / "predictions"
        / result["analysis_id"]
    )

    print(f"Output Directory: {output_dir}")

    print("=" * 72)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--mode",
        choices=["quick", "detailed"],
        default="quick",
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        choices=[1, 2, 3],
        default=3,
    )

    args = parser.parse_args()

    print("DeepTrace AI - Video Forensic Analysis")
    print("=" * 72)

    try:
        predictor = VideoPredictor(
            device=resolve_device(
                args.device
            )
        )

        result = predictor.analyze(
            video_path=args.video,
            generate_explanation=(
                args.mode == "detailed"
            ),
            top_k=args.top_k,
        )

    except (
        FileNotFoundError,
        ValueError,
        RuntimeError,
        OSError,
        cv2.error,
    ) as error:
        parser.exit(
            status=1,
            message=f"Video Analysis Error: {error}\n",
        )

    print_result(result)


if __name__ == "__main__":
    main()