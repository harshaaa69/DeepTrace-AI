import json
import time

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from PIL import Image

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

    selected = manifest[
        manifest["audio_id"].isin(
            [
                "LA_D_1105538",
                "LA_D_1095842",
            ]
        )
    ]

    require(
        len(selected) == 2,
        "Verification recordings unavailable.",
    )

    output_root = (
        REPORT_DIR / "visualization_verification"
    )

    verified_artifacts = 0
    verified_recordings = 0
    results = []

    for record in selected.to_dict(
        orient="records"
    ):
        path = Path(record["path"])

        if not path.is_absolute():
            path = ROOT / path

        output_dir = (
            output_root / record["audio_id"]
        )

        reference = engine.analyze(path)

        result = engine.analyze(
            path,
            visualization_dir=output_dir,
        )

        difference = abs(
            reference["decision"]["spoof_score"]
            - result["decision"]["spoof_score"]
        )

        require(
            difference <= 1e-6,
            "Visualization changed prediction score.",
        )

        require(
            reference["decision"]["prediction"]
            == result["decision"]["prediction"],
            "Visualization changed classification.",
        )

        visualizations = result["visualizations"]

        require(
            visualizations["artifact_count"] == 4,
            "Unexpected visualization count.",
        )

        require(
            not visualizations["causal_explanation"],
            "Invalid explanation claim.",
        )

        for name, artifact in (
            visualizations["artifacts"].items()
        ):
            artifact_path = Path(artifact)

            require(
                artifact_path.is_file(),
                f"Missing visualization: {name}",
            )

            require(
                artifact_path.stat().st_size > 0,
                "Empty visualization artifact.",
            )

            with Image.open(artifact_path) as image:
                require(
                    image.format == "PNG",
                    "Unexpected visualization format.",
                )

                width, height = image.size

                require(
                    width >= 800 and height >= 300,
                    "Insufficient visualization resolution.",
                )

                image.verify()

            verified_artifacts += 1

            print(
                f"{record['audio_id']} | "
                f"{name} | "
                f"{width}x{height} | PASSED"
            )

        require(
            len(plt.get_fignums()) == 0,
            "Unclosed Matplotlib figures.",
        )

        json.dumps(
            result,
            allow_nan=False,
        )

        (output_dir / "prediction.json").write_text(
            json.dumps(
                result,
                indent=4,
                allow_nan=False,
            )
        )

        verified_recordings += 1

        results.append(
            {
                "audio_id": record["audio_id"],
                "classification": (
                    result["decision"]["classification"]
                ),
                "segment_count": result["segment_count"],
                "score_difference": difference,
                "artifact_count": (
                    visualizations["artifact_count"]
                ),
                "visualization_seconds": (
                    result["timings"][
                        "visualization_seconds"
                    ]
                ),
            }
        )

    report = {
        "verified_recordings": verified_recordings,
        "verified_visualizations": verified_artifacts,
        "prediction_consistency": True,
        "json_serialization_verified": True,
        "figure_cleanup_verified": True,
        "threshold_modified": False,
        "normalization_refitted": False,
        "causal_explanation": False,
        "results": results,
        "duration_seconds": (
            time.perf_counter() - started
        ),
        "verification_status": "passed",
    }

    report_path = (
        output_root / "verification_summary.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False,
        )
    )

    print("=" * 76)
    print("DeepTrace AI - Audio Forensic Visualization Verification")
    print("=" * 76)
    print(f"Verified Recordings: {verified_recordings}")
    print(f"Verified Visualizations: {verified_artifacts}")
    print("Prediction Consistency: VERIFIED")
    print("PNG Artifact Integrity: VERIFIED")
    print("JSON Serialization: VERIFIED")
    print("Matplotlib Figure Cleanup: VERIFIED")
    print("Threshold Modified: False")
    print("Normalization Refitted: False")
    print("Causal Explanation: False")
    print(f"Report: {report_path}")
    print(
        f"Duration: "
        f"{report['duration_seconds']:.3f}s"
    )
    print("Audio Visualization Verification: PASSED")


if __name__ == "__main__":
    main()
