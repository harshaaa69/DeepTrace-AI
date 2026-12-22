import hashlib
import json
import math

from ml.audio_v2.config import ROOT, MODEL_DIR, REPORT_DIR
from ml.audio_v2.analyze_calibration import (
    load_scores,
    find_fpr_threshold,
    calculate_operating_metrics
)

TARGET_FPR = 0.01

CALIBRATION_DIR = REPORT_DIR / "calibration"

ANALYSIS_PATH = (
    CALIBRATION_DIR
    / "analysis"
    / "calibration_analysis_summary.json"
)

CHECKPOINT_PATH = (
    MODEL_DIR
    / "full"
    / "lfcc_standard"
    / "best_model.pth"
)

NORMALIZATION_PATH = (
    REPORT_DIR
    / "normalization"
    / "full"
    / "lfcc.json"
)

VERIFICATION_PATH = (
    REPORT_DIR
    / "training"
    / "full"
    / "lfcc_standard"
    / "checkpoint_verification.json"
)

SCORE_PATH = (
    CALIBRATION_DIR
    / "full_recording_scores.csv"
)

OUTPUT_PATH = CALIBRATION_DIR / "threshold_config.json"


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Threshold already frozen: {OUTPUT_PATH}"
        )

    analysis = json.loads(
        ANALYSIS_PATH.read_text()
    )

    verification = json.loads(
        VERIFICATION_PATH.read_text()
    )

    if (
        analysis["status"] != "completed"
        or analysis["evaluation_partition_used"]
        or verification["verification_status"] != "passed"
        or verification["evaluation_partition_used"]
    ):
        raise RuntimeError(
            "Calibration prerequisites failed"
        )

    datasets, metadata = load_scores()

    frame = datasets["full"]

    checkpoint_hash = file_hash(
        CHECKPOINT_PATH
    )

    if not (
        checkpoint_hash
        == metadata["full"]["checkpoint_sha256"]
        == analysis["final_model_checkpoint_sha256"]
        == verification["checkpoint_sha256"]
    ):
        raise RuntimeError(
            "Final checkpoint fingerprint mismatch"
        )

    threshold = find_fpr_threshold(
        frame,
        TARGET_FPR
    )

    metrics = calculate_operating_metrics(
        frame,
        threshold
    )

    candidates = [
        item
        for item in analysis["final_model_candidate_policies"]
        if math.isclose(
            item["target_fpr"],
            TARGET_FPR,
            abs_tol=1e-12
        )
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            "Selected policy not found"
        )

    candidate = candidates[0]

    if threshold != candidate["threshold"]:
        raise RuntimeError(
            "Threshold reproduction failed"
        )

    if not 0 < threshold < 1:
        raise RuntimeError(
            "Invalid decision threshold"
        )

    if metrics["false_positive_rate"] > TARGET_FPR:
        raise RuntimeError(
            "False positive constraint violated"
        )

    for key in (
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives"
    ):
        if metrics[key] != candidate[key]:
            raise RuntimeError(
                f"Metric reproduction failed: {key}"
            )

    configuration = {
        "model_version": "audio_v2",
        "architecture": "Masked Residual CNN",
        "representation": "lfcc",
        "experiment": "lfcc_standard",
        "fold": "full",
        "best_epoch": verification["best_epoch"],
        "model_parameters": verification["model_parameters"],
        "threshold": threshold,
        "threshold_policy": "development_fpr_constrained",
        "target_false_positive_rate": TARGET_FPR,
        "decision_rule": "spoof_score >= threshold",
        "recording_aggregation": "mean_segment_sigmoid",
        "calibration_partition": "dev",
        "calibration_recordings": len(frame),
        "calibration_metrics": metrics,
        "checkpoint_path": str(
            CHECKPOINT_PATH.relative_to(ROOT)
        ),
        "checkpoint_sha256": checkpoint_hash,
        "normalization_path": str(
            NORMALIZATION_PATH.relative_to(ROOT)
        ),
        "normalization_sha256": file_hash(
            NORMALIZATION_PATH
        ),
        "calibration_scores_sha256": file_hash(
            SCORE_PATH
        ),
        "calibration_analysis_sha256": file_hash(
            ANALYSIS_PATH
        ),
        "evaluation_partition_used": False,
        "threshold_frozen": True,
        "status": "completed"
    }

    with OUTPUT_PATH.open("x") as file:
        json.dump(
            configuration,
            file,
            indent=4,
            allow_nan=False
        )

    print("=" * 76)
    print("DeepTrace AI - Audio V2 Threshold Freezing")
    print("=" * 76)

    print(f"Selected Threshold: {threshold:.17g}")
    print(f"Target FPR: {TARGET_FPR * 100:.4f}%")

    print(
        f"Actual Development FPR: "
        f"{metrics['false_positive_rate'] * 100:.6f}%"
    )

    print(
        f"Development Recall: "
        f"{metrics['recall'] * 100:.6f}%"
    )

    print(
        f"Development Balanced Accuracy: "
        f"{metrics['balanced_accuracy'] * 100:.6f}%"
    )

    print(f"True Negatives: {metrics['true_negatives']}")
    print(f"False Positives: {metrics['false_positives']}")
    print(f"False Negatives: {metrics['false_negatives']}")
    print(f"True Positives: {metrics['true_positives']}")
    print(f"Checkpoint SHA256: {checkpoint_hash}")
    print("Evaluation Partition Used: False")
    print("Threshold Frozen: True")
    print(f"Configuration: {OUTPUT_PATH}")
    print("Threshold Freezing: COMPLETED")


if __name__ == "__main__":
    main()