import hashlib
import json
import shutil
import subprocess
import tempfile
import time
import uuid

from pathlib import Path

import numpy as np
import soundfile as sf

from PIL import Image

from ml.audio_v2.config import ROOT, REPORT_DIR

from ml.audio_v2.predict import AudioPredictor

from ml.audio_v2.production_model import (
    ProductionAudioModel,
    DEFAULT_CHECKPOINT,
    DEFAULT_NORMALIZATION,
    DEFAULT_THRESHOLD,
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def file_hash(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def convert_audio(source, destination, options=None):
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-i",
        str(source),
        *(options or []),
        str(destination),
    ]

    subprocess.run(
        command,
        check=True,
        capture_output=True,
        timeout=60,
    )

    require(
        destination.is_file(),
        "Audio conversion failed.",
    )


def verify_report(result, source, prediction_ids):
    prediction_id = result["prediction_id"]

    require(
        uuid.UUID(hex=prediction_id).hex
        == prediction_id,
        "Invalid prediction identifier.",
    )

    require(
        prediction_id not in prediction_ids,
        "Duplicate prediction identifier.",
    )

    prediction_ids.add(prediction_id)

    directory = Path(
        result["report"]["directory"]
    )

    report_path = (
        directory / result["report"]["filename"]
    )

    require(
        report_path.is_file(),
        "Prediction report missing.",
    )

    saved = json.loads(
        report_path.read_text(
            encoding="utf-8"
        )
    )

    require(
        saved == result,
        "Saved prediction report mismatch.",
    )

    require(
        not (directory / "prediction.json.tmp").exists(),
        "Temporary report was not removed.",
    )

    if result["status"] == "completed":
        require(
            result["metadata"]["source_sha256"]
            == file_hash(source),
            "Source fingerprint mismatch.",
        )

        score = result["decision"]["spoof_score"]
        threshold = result["decision"]["threshold"]

        require(
            result["decision"]["prediction"]
            == int(score >= threshold),
            "Recording decision mismatch.",
        )

        require(
            result["segment_count"]
            == len(result["segments"]),
            "Segment count mismatch.",
        )

        scores = [
            segment["spoof_score"]
            for segment in result["segments"]
        ]

        require(
            abs(
                float(np.mean(scores)) - score
            ) <= 1e-12,
            "Recording aggregation mismatch.",
        )

    if "visualizations" in result:
        artifacts = result["visualizations"]["artifacts"]

        require(
            len(artifacts) == 4,
            "Visualization count mismatch.",
        )

        for artifact in artifacts.values():
            relative = Path(artifact)

            require(
                not relative.is_absolute()
                and ".." not in relative.parts,
                "Non-portable artifact path.",
            )

            path = directory / relative

            require(
                path.is_file(),
                "Visualization missing.",
            )

            with Image.open(path) as image:
                require(
                    image.format == "PNG",
                    "Invalid visualization format.",
                )

                image.verify()

    json.dumps(
        result,
        allow_nan=False,
    )


def main():
    started = time.perf_counter()

    source = (
        ROOT
        / "datasets/raw/asvspoof/LA"
        / "ASVspoof2019_LA_dev/flac"
        / "LA_D_1095842.flac"
    )

    require(
        source.is_file(),
        "Verification source unavailable.",
    )

    original_hashes = {
        "checkpoint": file_hash(DEFAULT_CHECKPOINT),
        "normalization": file_hash(DEFAULT_NORMALIZATION),
        "threshold": file_hash(DEFAULT_THRESHOLD),
    }

    prediction_ids = set()
    format_results = []
    rejected_results = []
    integrity_results = []

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)

        input_dir = root / "inputs"
        output_dir = root / "predictions"
        artifact_dir = root / "artifacts"

        input_dir.mkdir()
        artifact_dir.mkdir()

        checkpoint = artifact_dir / "best_model.pth"
        normalization = artifact_dir / "lfcc.json"
        threshold = artifact_dir / "threshold_config.json"

        shutil.copy2(DEFAULT_CHECKPOINT, checkpoint)
        shutil.copy2(DEFAULT_NORMALIZATION, normalization)
        shutil.copy2(DEFAULT_THRESHOLD, threshold)

        arguments = {
            "checkpoint_path": checkpoint,
            "normalization_path": normalization,
            "threshold_path": threshold,
            "output_dir": output_dir,
        }

        predictor = AudioPredictor(
            **arguments,
            device="mps",
            batch_size=32,
        )

        formats = {
            "wav": [],
            "mp3": ["-b:a", "128k"],
            "flac": [],
            "m4a": ["-c:a", "aac", "-b:a", "128k"],
            "aac": ["-c:a", "aac", "-b:a", "128k"],
            "ogg": ["-c:a", "libopus", "-b:a", "64k"],
        }

        for extension, options in formats.items():
            path = input_dir / f"sample.{extension}"

            convert_audio(
                source,
                path,
                options,
            )

            result = predictor.analyze(
                path,
                mode="quick",
            )

            require(
                result["status"] == "completed",
                f"Format rejected: {extension}",
            )

            verify_report(
                result,
                path,
                prediction_ids,
            )

            format_results.append(
                {
                    "format": extension,
                    "classification": (
                        result["decision"]["classification"]
                    ),
                    "spoof_score": (
                        result["decision"]["spoof_score"]
                    ),
                    "segments": result["segment_count"],
                    "analysis_seconds": (
                        result["timings"]["analysis_seconds"]
                    ),
                }
            )

            print(
                f"{extension.upper()} | "
                f"{result['decision']['classification']} | "
                f"{result['decision']['spoof_score']:.10f} | "
                "PASSED"
            )

        stereo_path = input_dir / "stereo_44100.wav"

        convert_audio(
            source,
            stereo_path,
            ["-ac", "2", "-ar", "44100"],
        )

        stereo_result = predictor.analyze(
            stereo_path,
            mode="quick",
        )

        require(
            stereo_result["status"] == "completed",
            "Stereo audio analysis failed.",
        )

        metadata = stereo_result["metadata"]

        require(
            metadata["original_channels"] == 2
            and metadata["original_sample_rate"] == 44100
            and metadata["channels"] == 1
            and metadata["sample_rate"] == 16000,
            "Audio conversion metadata mismatch.",
        )

        verify_report(
            stereo_result,
            stereo_path,
            prediction_ids,
        )

        print("Stereo 44.1 kHz Conversion: PASSED")

        native_path = input_dir / "sample.flac"

        reference = predictor.analyze(
            native_path,
            mode="quick",
        )

        detailed = predictor.analyze(
            native_path,
            mode="detailed",
        )

        cpu_predictor = AudioPredictor(
            **arguments,
            device="cpu",
            batch_size=32,
        )

        cpu_result = cpu_predictor.analyze(
            native_path,
            mode="quick",
        )

        single_predictor = AudioPredictor(
            **arguments,
            device="mps",
            batch_size=1,
        )

        single_result = single_predictor.analyze(
            native_path,
            mode="quick",
        )

        for result in (
            reference,
            detailed,
            cpu_result,
            single_result,
        ):
            require(
                result["status"] == "completed",
                "Consistency analysis failed.",
            )

            verify_report(
                result,
                native_path,
                prediction_ids,
            )

        reference_score = (
            reference["decision"]["spoof_score"]
        )

        consistency = {}

        for name, result in (
            ("quick_vs_detailed", detailed),
            ("mps_vs_cpu", cpu_result),
            ("batch_32_vs_batch_1", single_result),
        ):
            difference = abs(
                reference_score
                - result["decision"]["spoof_score"]
            )

            require(
                difference <= 1e-4,
                f"Score consistency failed: {name}",
            )

            require(
                result["decision"]["prediction"]
                == reference["decision"]["prediction"],
                f"Classification mismatch: {name}",
            )

            consistency[name] = difference

            print(
                f"{name} | "
                f"Difference: {difference:.12f} | PASSED"
            )

        missing = input_dir / "missing.wav"

        empty = input_dir / "empty.wav"
        empty.touch()

        corrupt = input_dir / "corrupt.wav"
        corrupt.write_bytes(
            b"Invalid audio data"
        )

        unsupported = input_dir / "unsupported.txt"
        unsupported.write_text(
            "Not an audio file."
        )

        silent = input_dir / "silent.wav"

        sf.write(
            silent,
            np.zeros(32000, dtype=np.float32),
            16000,
        )

        short = input_dir / "short.wav"

        timestamps = (
            np.arange(8000) / 16000
        )

        sf.write(
            short,
            0.25 * np.sin(
                2 * np.pi * 440 * timestamps
            ),
            16000,
        )

        for path in (
            missing,
            empty,
            corrupt,
            unsupported,
            silent,
            short,
        ):
            result = predictor.analyze(
                path,
                mode="detailed",
            )

            require(
                result["status"] == "rejected",
                f"Invalid input accepted: {path.name}",
            )

            require(
                result["decision"] is None
                and result["segment_count"] == 0
                and not result["segments"]
                and "visualizations" not in result,
                "Invalid input generated predictions.",
            )

            verify_report(
                result,
                path,
                prediction_ids,
            )

            rejected_results.append(
                {
                    "filename": path.name,
                    "reason": result["error"],
                }
            )

            print(
                f"{path.name} | REJECTED | PASSED"
            )

        for name, path in (
            ("checkpoint", checkpoint),
            ("normalization", normalization),
            ("threshold", threshold),
        ):
            original = path.read_bytes()

            try:
                if name == "threshold":
                    configuration = json.loads(
                        original
                    )

                    configuration["threshold"] = 0.5

                    path.write_text(
                        json.dumps(configuration)
                    )

                else:
                    path.write_bytes(
                        original + b"\n"
                    )

                try:
                    ProductionAudioModel(
                        checkpoint_path=checkpoint,
                        normalization_path=normalization,
                        threshold_path=threshold,
                        device="cpu",
                    )

                except RuntimeError as error:
                    require(
                        "fingerprint mismatch" in str(error),
                        "Unexpected integrity failure.",
                    )

                    integrity_results.append(name)

                    print(
                        f"{name} tampering | "
                        "REJECTED | PASSED"
                    )

                else:
                    raise RuntimeError(
                        f"Modified {name} was accepted."
                    )

            finally:
                path.write_bytes(original)

        restored_model = ProductionAudioModel(
            checkpoint_path=checkpoint,
            normalization_path=normalization,
            threshold_path=threshold,
            device="cpu",
        )

        require(
            restored_model.model_parameters == 340529,
            "Restored model verification failed.",
        )

    current_hashes = {
        "checkpoint": file_hash(DEFAULT_CHECKPOINT),
        "normalization": file_hash(DEFAULT_NORMALIZATION),
        "threshold": file_hash(DEFAULT_THRESHOLD),
    }

    require(
        original_hashes == current_hashes,
        "Original production artifacts were modified.",
    )

    report = {
        "supported_formats_verified": len(format_results),
        "format_results": format_results,
        "stereo_resampling_verified": True,
        "prediction_consistency": consistency,
        "invalid_inputs_rejected": len(rejected_results),
        "rejected_inputs": rejected_results,
        "tampered_artifacts_rejected": integrity_results,
        "unique_prediction_ids": len(prediction_ids),
        "report_integrity_verified": True,
        "relative_visualization_paths_verified": True,
        "original_artifacts_unchanged": True,
        "threshold_modified": False,
        "normalization_refitted": False,
        "independent_external_testing": False,
        "duration_seconds": (
            time.perf_counter() - started
        ),
        "verification_status": "passed",
    }

    output = (
        REPORT_DIR
        / "functional_verification.json"
    )

    output.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False,
        )
    )

    print("=" * 76)
    print("DeepTrace AI - Audio Functional Verification")
    print("=" * 76)
    print(f"Supported Formats: {len(format_results)}/6")
    print("Stereo Resampling: VERIFIED")
    print("CPU and MPS Consistency: VERIFIED")
    print("Batch Size Independence: VERIFIED")
    print("Quick and Detailed Consistency: VERIFIED")
    print(f"Invalid Inputs Rejected: {len(rejected_results)}/6")
    print(f"Tampered Artifacts Rejected: {len(integrity_results)}/3")
    print(f"Unique Prediction IDs: {len(prediction_ids)}")
    print("Report Integrity: VERIFIED")
    print("Relative Artifact Paths: VERIFIED")
    print("Original Artifacts Unchanged: VERIFIED")
    print(f"Duration: {report['duration_seconds']:.3f}s")
    print(f"Report: {output}")
    print("Audio Functional Verification: PASSED")


if __name__ == "__main__":
    main()