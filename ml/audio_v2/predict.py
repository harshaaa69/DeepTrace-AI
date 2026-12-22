import argparse
import json
import sys
import time
import uuid

from datetime import datetime, timezone
from pathlib import Path

from ml.audio_v2.config import REPORT_DIR

from ml.audio_v2.decoder import AudioInputError

from ml.audio_v2.production_model import (
    DEFAULT_CHECKPOINT,
    DEFAULT_NORMALIZATION,
    DEFAULT_THRESHOLD,
)

from ml.audio_v2.upload_inference import (
    AudioUploadInference,
)


DEFAULT_OUTPUT_DIR = REPORT_DIR / "predictions"


class AudioPredictor:
    def __init__(
        self,
        checkpoint_path=DEFAULT_CHECKPOINT,
        normalization_path=DEFAULT_NORMALIZATION,
        threshold_path=DEFAULT_THRESHOLD,
        output_dir=DEFAULT_OUTPUT_DIR,
        device="auto",
        batch_size=32,
    ):
        started = time.perf_counter()

        self.engine = AudioUploadInference(
            checkpoint_path=checkpoint_path,
            normalization_path=normalization_path,
            threshold_path=threshold_path,
            device=device,
            batch_size=batch_size,
        )

        self.output_dir = Path(
            output_dir
        ).expanduser().resolve()

        self.initialization_seconds = (
            time.perf_counter() - started
        )

    def analyze(self, audio_path, mode="quick"):
        if mode not in ("quick", "detailed"):
            raise ValueError(
                "Mode must be quick or detailed."
            )

        started = time.perf_counter()

        prediction_id = uuid.uuid4().hex

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        prediction_dir = (
            self.output_dir / prediction_id
        )

        visualization_dir = (
            prediction_dir / "visualizations"
            if mode == "detailed"
            else None
        )

        try:
            result = self.engine.analyze(
                audio_path,
                visualization_dir=visualization_dir,
            )

        except AudioInputError as error:
            result = {
                "status": "rejected",
                "media_type": "audio",
                "metadata": {
                    "filename": Path(audio_path).name,
                },
                "decision": None,
                "segment_count": 0,
                "segments": [],
                "error": str(error),
                "model": (
                    self.engine.production_model.get_metadata()
                ),
                "limitations": [
                    "No classification was generated.",
                    "The supplied audio failed input validation.",
                ],
            }

        prediction_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        result["prediction_id"] = prediction_id
        result["created_at_utc"] = timestamp
        result["analysis_mode"] = mode

        result.setdefault("timings", {})

        result["timings"]["model_initialization_seconds"] = (
            self.initialization_seconds
        )

        result["timings"]["analysis_seconds"] = (
            time.perf_counter() - started
        )

        if "visualizations" in result:
            artifacts = result["visualizations"]["artifacts"]

            result["visualizations"]["artifacts"] = {
                key: Path(value).relative_to(
                    prediction_dir
                ).as_posix()
                for key, value in artifacts.items()
            }

        result["report"] = {
            "directory": str(prediction_dir),
            "filename": "prediction.json",
        }

        report_path = (
            prediction_dir / "prediction.json"
        )

        temporary_path = (
            prediction_dir / "prediction.json.tmp"
        )

        temporary_path.write_text(
            json.dumps(
                result,
                indent=4,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        temporary_path.replace(report_path)

        return result


def print_summary(result):
    print("=" * 76)
    print("DeepTrace AI - Audio Deepfake Detection")
    print("=" * 76)

    print(
        f"Prediction ID: {result['prediction_id']}"
    )

    print(
        f"File: {result['metadata']['filename']}"
    )

    print(
        f"Mode: {result['analysis_mode']}"
    )

    print(
        f"Device: {result['model']['device']}"
    )

    print(
        f"Status: {result['status'].upper()}"
    )

    if result["status"] == "completed":
        decision = result["decision"]

        print(
            f"Classification: "
            f"{decision['classification']}"
        )

        print(
            f"Spoof Score: "
            f"{decision['spoof_score']:.10f}"
        )

        print(
            f"Frozen Threshold: "
            f"{decision['threshold']:.10f}"
        )

        print(
            f"Audio Duration: "
            f"{result['metadata']['duration_seconds']:.3f}s"
        )

        print(
            f"Segments: {result['segment_count']}"
        )

        print(
            f"Source SHA-256: "
            f"{result['metadata']['source_sha256']}"
        )

        print(
            f"Inference Duration: "
            f"{result['timings']['inference_seconds']:.3f}s"
        )

        if "visualizations" in result:
            print(
                f"Visualizations: "
                f"{result['visualizations']['artifact_count']}"
            )

        print(
            "Score Interpretation: "
            "Uncalibrated model spoof score"
        )

    else:
        print(
            f"Reason: {result['error']}"
        )

        print("Classification: Not generated")

    print(
        f"Analysis Duration: "
        f"{result['timings']['analysis_seconds']:.3f}s"
    )

    report_path = (
        Path(result["report"]["directory"])
        / result["report"]["filename"]
    )

    print(f"Report: {report_path}")
    print("=" * 76)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "DeepTrace AI standalone audio "
            "deepfake detection"
        )
    )

    parser.add_argument(
        "--audio",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--mode",
        choices=("quick", "detailed"),
        default="quick",
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )

    parser.add_argument(
        "--normalization",
        type=Path,
        default=DEFAULT_NORMALIZATION,
    )

    parser.add_argument(
        "--threshold-config",
        type=Path,
        default=DEFAULT_THRESHOLD,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--json",
        action="store_true",
    )

    args = parser.parse_args()

    try:
        predictor = AudioPredictor(
            checkpoint_path=args.checkpoint,
            normalization_path=args.normalization,
            threshold_path=args.threshold_config,
            output_dir=args.output_dir,
            device=args.device,
            batch_size=args.batch_size,
        )

        result = predictor.analyze(
            args.audio,
            mode=args.mode,
        )

    except Exception as error:
        print(
            f"Audio analysis failed: {error}",
            file=sys.stderr,
        )

        return 1

    if args.json:
        print(
            json.dumps(
                result,
                indent=4,
                allow_nan=False,
            )
        )

    else:
        print_summary(result)

    return (
        0
        if result["status"] == "completed"
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())