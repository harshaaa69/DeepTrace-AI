import json
import time

from pathlib import Path

import numpy as np
import pandas as pd

from ml.audio_v2.config import ROOT, REPORT_DIR

from ml.audio_v2.upload_inference import (
    AudioUploadInference,
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    started = time.perf_counter()

    engine = AudioUploadInference(
        device="mps",
        batch_size=32,
    )

    manifest = pd.read_csv(
        ROOT / "datasets/manifests/audio_dev.csv",
        keep_default_na=False,
    )

    reference_scores = pd.read_csv(
        REPORT_DIR
        / "calibration/full_recording_scores.csv",
        keep_default_na=False,
    )

    records = manifest.merge(
        reference_scores[
            [
                "audio_id",
                "spoof_score",
            ]
        ],
        on="audio_id",
        validate="one_to_one",
    )

    require(
        len(records) == 24844,
        "Development recording alignment mismatch.",
    )

    selected = pd.concat(
        [
            records[
                (records["label"] == 0)
                & (records["duration_seconds"] < 4)
                & (records["duration_seconds"] >= 1)
            ].head(1),
            records[
                (records["label"] == 0)
                & (records["duration_seconds"] > 6)
            ].head(1),
            records[
                (records["label"] == 1)
                & (records["duration_seconds"] < 4)
                & (records["duration_seconds"] >= 1)
            ].head(1),
            records[
                (records["label"] == 1)
                & (records["duration_seconds"] > 6)
            ].head(1),
        ],
        ignore_index=True,
    )

    require(
        len(selected) == 4,
        "Unable to select verification recordings.",
    )

    threshold = engine.production_model.threshold

    maximum_difference = 0.0
    verified_segments = 0
    matching_predictions = 0
    results = []

    for record in selected.to_dict(
        orient="records"
    ):
        path = Path(record["path"])

        if not path.is_absolute():
            path = ROOT / path

        result = engine.analyze(path)

        expected_score = float(
            record["spoof_score"]
        )

        actual_score = float(
            result["decision"]["spoof_score"]
        )

        difference = abs(
            expected_score - actual_score
        )

        maximum_difference = max(
            maximum_difference,
            difference,
        )

        require(
            difference <= 1e-4,
            "Upload score differs from benchmark score.",
        )

        expected_prediction = int(
            expected_score >= threshold
        )

        require(
            result["decision"]["prediction"]
            == expected_prediction,
            "Recording prediction mismatch.",
        )

        require(
            result["decision"]["threshold"]
            == threshold,
            "Frozen threshold mismatch.",
        )

        require(
            result["segment_count"]
            == len(result["segments"]),
            "Segment count mismatch.",
        )

        segment_scores = np.asarray(
            [
                segment["spoof_score"]
                for segment in result["segments"]
            ],
            dtype=np.float64,
        )

        require(
            abs(
                np.mean(segment_scores)
                - actual_score
            ) <= 1e-12,
            "Recording aggregation mismatch.",
        )

        json.dumps(
            result,
            allow_nan=False,
        )

        verified_segments += result["segment_count"]
        matching_predictions += 1

        results.append(
            {
                "audio_id": record["audio_id"],
                "label": int(record["label"]),
                "segments": result["segment_count"],
                "reference_score": expected_score,
                "upload_score": actual_score,
                "absolute_difference": difference,
                "classification": (
                    result["decision"]["classification"]
                ),
            }
        )

        print(
            f"{record['audio_id']} | "
            f"Segments: {result['segment_count']} | "
            f"Reference: {expected_score:.10f} | "
            f"Upload: {actual_score:.10f} | "
            "PASSED"
        )

    below = float(
        np.nextafter(threshold, -np.inf)
    )

    above = float(
        np.nextafter(threshold, np.inf)
    )

    require(
        engine.classify_score(below)["prediction"] == 0,
        "Below-threshold classification failed.",
    )

    require(
        engine.classify_score(threshold)["prediction"] == 1,
        "Threshold boundary classification failed.",
    )

    require(
        engine.classify_score(above)["prediction"] == 1,
        "Above-threshold classification failed.",
    )

    invalid_cases = [
        [],
        [-0.1],
        [1.1],
        [np.nan],
        [np.inf],
        [[0.1, 0.2]],
    ]

    rejected_cases = 0

    for values in invalid_cases:
        try:
            engine.aggregate_scores(values)

        except ValueError:
            rejected_cases += 1

        else:
            raise RuntimeError(
                "Invalid aggregation input accepted."
            )

    report = {
        "device": str(
            engine.production_model.device
        ),
        "source_partition": "dev",
        "verified_recordings": len(results),
        "verified_segments": verified_segments,
        "matching_predictions": matching_predictions,
        "maximum_score_difference": maximum_difference,
        "threshold": threshold,
        "threshold_boundary_verified": True,
        "rejected_invalid_aggregation_inputs": rejected_cases,
        "json_serialization_verified": True,
        "threshold_modified": False,
        "normalization_refitted": False,
        "evaluation_partition_used": False,
        "results": results,
        "verification_duration_seconds": (
            time.perf_counter() - started
        ),
        "verification_status": "passed",
    }

    output = (
        REPORT_DIR
        / "upload_inference_verification.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False,
        )
    )

    print("=" * 76)
    print("DeepTrace AI - Audio Upload Inference Verification")
    print("=" * 76)
    print(f"Verified Recordings: {len(results)}")
    print(f"Verified Segments: {verified_segments}")
    print(f"Matching Predictions: {matching_predictions}")
    print(
        f"Maximum Score Difference: "
        f"{maximum_difference:.12f}"
    )
    print(f"Frozen Threshold: {threshold:.19f}")
    print("Recording Aggregation: VERIFIED")
    print("Threshold Boundary: VERIFIED")
    print("JSON Serialization: VERIFIED")
    print(f"Rejected Invalid Inputs: {rejected_cases}")
    print("Threshold Modified: False")
    print("Normalization Refitted: False")
    print("Evaluation Partition Used: False")
    print(
        f"Duration: "
        f"{report['verification_duration_seconds']:.3f}s"
    )
    print(f"Report: {output}")
    print("Audio Upload Inference Verification: PASSED")


if __name__ == "__main__":
    main()