import argparse
import csv
import json
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import roc_curve

from ml.audio.config import (
    REPORT_DIR,
    BATCH_SIZE,
)

from ml.audio.inference import (
    ARCHITECTURE,
    load_audio_model,
    predict_dataset,
)

from ml.audio.metrics import (
    calculate_eer,
    calculate_audio_metrics,
)


THRESHOLD_PATH = (
    REPORT_DIR / "threshold_config.json"
)


def select_threshold(labels, scores):
    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    scores = np.asarray(
        scores,
        dtype=np.float64,
    )

    eer_result = calculate_eer(
        labels,
        scores,
    )

    bonafide_scores = scores[
        labels == 0
    ]

    spoof_scores = scores[
        labels == 1
    ]

    maximum_bonafide_score = float(
        bonafide_scores.max()
    )

    minimum_spoof_score = float(
        spoof_scores.min()
    )

    separation_margin = (
        minimum_spoof_score
        - maximum_bonafide_score
    )

    if separation_margin > 0:
        threshold = float(
            maximum_bonafide_score
            + separation_margin / 2
        )

        method = (
            "Perfect Class Separation Midpoint"
        )

    else:
        threshold = float(
            eer_result["eer_threshold"]
        )

        method = (
            "Empirical EER Operating Threshold"
        )

    if not np.isfinite(threshold):
        raise RuntimeError(
            "Non-finite selected threshold."
        )

    if not 0 <= threshold <= 1:
        raise RuntimeError(
            "Selected threshold outside valid range."
        )

    return {
        "optimization_method": method,
        "optimal_threshold": threshold,
        "empirical_eer_threshold": (
            eer_result["eer_threshold"]
        ),
        "development_eer": (
            eer_result["eer"]
        ),
        "maximum_bonafide_score": (
            maximum_bonafide_score
        ),
        "minimum_spoof_score": (
            minimum_spoof_score
        ),
        "class_separation_margin": (
            separation_margin
        ),
        "perfect_class_separation": (
            separation_margin > 0
        ),
    }


def summarize_scores(scores):
    return {
        "minimum": float(scores.min()),
        "maximum": float(scores.max()),
        "mean": float(scores.mean()),
        "median": float(np.median(scores)),
        "standard_deviation": float(
            scores.std()
        ),
        "percentile_5": float(
            np.percentile(scores, 5)
        ),
        "percentile_95": float(
            np.percentile(scores, 95)
        ),
    }


def save_predictions(
    predictions,
    threshold,
):
    path = (
        REPORT_DIR
        / "development_predictions.csv"
    )

    rows = []

    for prediction in predictions:
        score = prediction["fake_score"]

        default_prediction = int(
            score >= 0.5
        )

        optimized_prediction = int(
            score >= threshold
        )

        rows.append(
            {
                **prediction,
                "default_prediction": (
                    default_prediction
                ),
                "optimized_prediction": (
                    optimized_prediction
                ),
                "default_correct": int(
                    default_prediction
                    == prediction["label"]
                ),
                "optimized_correct": int(
                    optimized_prediction
                    == prediction["label"]
                ),
            }
        )

    temporary_path = path.with_suffix(
        ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    temporary_path.replace(path)

    return path


def save_score_distribution(
    labels,
    scores,
    threshold,
):
    figure, axis = plt.subplots(
        figsize=(11, 6)
    )

    bins = np.linspace(
        0,
        1,
        101,
    ).tolist()

    axis.hist(
        scores[labels == 0],
        bins=bins,
        density=True,
        alpha=0.65,
        color="#238b68",
        label="Bona fide",
    )

    axis.hist(
        scores[labels == 1],
        bins=bins,
        density=True,
        alpha=0.65,
        color="#c94b50",
        label="Spoof",
    )

    axis.axvline(
        0.5,
        color="#666666",
        linestyle=":",
        linewidth=2,
        label="Default threshold: 0.5",
    )

    axis.axvline(
        threshold,
        color="#275dad",
        linestyle="--",
        linewidth=2,
        label=f"Selected threshold: {threshold:.6f}",
    )

    axis.set_title(
        "Development Recording Score Distribution"
    )

    axis.set_xlabel(
        "Recording-Level Fake Score"
    )

    axis.set_ylabel(
        "Density"
    )

    axis.set_xlim(0, 1)
    axis.grid(alpha=0.2)
    axis.legend()

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR
        / "development_score_distribution.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_threshold_curve(
    labels,
    scores,
    threshold,
):
    fpr, tpr, _ = roc_curve(
        labels,
        scores,
        pos_label=1,
        drop_intermediate=False,
    )

    sorted_bonafide = np.sort(
        scores[labels == 0]
    )

    sorted_spoof = np.sort(
        scores[labels == 1]
    )

    thresholds = np.unique(
        np.concatenate(
            (
                np.linspace(0, 1, 2001),
                scores,
                np.asarray([0.5, threshold]),
            )
        )
    )

    false_positive_rates = (
        1.0
        - np.searchsorted(
            sorted_bonafide,
            thresholds,
            side="left",
        )
        / len(sorted_bonafide)
    )

    false_negative_rates = (
        np.searchsorted(
            sorted_spoof,
            thresholds,
            side="left",
        )
        / len(sorted_spoof)
    )

    figure, axis = plt.subplots(
        figsize=(11, 6)
    )

    axis.plot(
        thresholds,
        false_positive_rates * 100,
        label="Bona fide rejection rate",
        color="#c94b50",
    )

    axis.plot(
        thresholds,
        false_negative_rates * 100,
        label="Spoof acceptance rate",
        color="#275dad",
    )

    axis.axvline(
        threshold,
        linestyle="--",
        color="#238b68",
        label=f"Selected threshold: {threshold:.6f}",
    )

    axis.set_xlabel(
        "Classification Threshold"
    )

    axis.set_ylabel(
        "Error Rate (%)"
    )

    axis.set_title(
        "Development Threshold Optimization"
    )

    axis.set_xlim(0, 1)
    axis.grid(alpha=0.2)
    axis.legend()

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR / "threshold_optimization.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)

    figure, axis = plt.subplots(
        figsize=(7, 7)
    )

    axis.plot(
        fpr,
        tpr,
        color="#275dad",
        linewidth=2,
        label="Audio CNN",
    )

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="#888888",
        label="Random classifier",
    )

    axis.set_title(
        "Development ROC Curve"
    )

    axis.set_xlabel(
        "False Positive Rate"
    )

    axis.set_ylabel(
        "True Positive Rate"
    )

    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.2)
    axis.legend(loc="lower right")

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR / "development_roc_curve.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)


def print_metrics(
    default_metrics,
    optimized_metrics,
):
    print("=" * 78)

    print(
        f"{'Metric':<28}"
        f"{'Default':>22}"
        f"{'Optimized':>22}"
    )

    print("-" * 78)

    for key in (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
        "eer",
    ):
        name = (
            "EER"
            if key == "eer"
            else key.replace("_", " ").title()
        )

        print(
            f"{name:<28}"
            f"{default_metrics[key] * 100:>21.6f}%"
            f"{optimized_metrics[key] * 100:>21.6f}%"
        )

    for key in (
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
    ):
        print(
            f"{key.replace('_', ' ').title():<28}"
            f"{default_metrics[key]:>22}"
            f"{optimized_metrics[key]:>22}"
        )

    print("=" * 78)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error(
            "Batch size must be positive."
        )

    start_time = time.perf_counter()

    bundle = load_audio_model()

    checkpoint = bundle["checkpoint"]

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "DeepTrace AI - Audio Threshold Optimization"
    )

    print("=" * 78)
    print(f"Architecture: {ARCHITECTURE}")
    print(f"Device: {bundle['device']}")
    print(f"Checkpoint Epoch: {checkpoint['epoch']}")

    print(
        f"Checkpoint SHA256: "
        f"{bundle['checkpoint_sha256']}"
    )

    print("Dataset Partition: Development Only")
    print("Recording Aggregation: Mean Segment Score")
    print("Evaluation Partition: Not Used")
    print("=" * 78)

    predictions = predict_dataset(
        bundle,
        split="dev",
        batch_size=args.batch_size,
    )

    labels = predictions[
        "recording_labels"
    ]

    scores = predictions[
        "recording_scores"
    ]

    if predictions["recording_count"] != 24844:
        raise RuntimeError(
            "Unexpected development recording count."
        )

    if predictions["segment_count"] != 34047:
        raise RuntimeError(
            "Unexpected development segment count."
        )

    selection = select_threshold(
        labels,
        scores,
    )

    threshold = selection[
        "optimal_threshold"
    ]

    default_metrics = calculate_audio_metrics(
        labels,
        scores,
        threshold=0.5,
    )

    optimized_metrics = calculate_audio_metrics(
        labels,
        scores,
        threshold=threshold,
    )

    saved_metrics = checkpoint[
        "development_metrics"
    ]

    for key in (
        "accuracy",
        "balanced_accuracy",
        "roc_auc",
        "eer",
    ):
        if not np.isclose(
            default_metrics[key],
            saved_metrics[key],
            rtol=0,
            atol=1e-8,
        ):
            raise RuntimeError(
                f"Checkpoint metric reproduction mismatch: {key}"
            )

    print("=" * 78)
    print("Checkpoint Metric Reproduction: PASSED")
    print("=" * 78)

    print(
        f"Development Recordings: "
        f"{predictions['recording_count']}"
    )

    print(
        f"Development Spectrograms: "
        f"{predictions['segment_count']}"
    )

    print(
        f"Maximum Bona fide Score: "
        f"{selection['maximum_bonafide_score']:.10f}"
    )

    print(
        f"Minimum Spoof Score: "
        f"{selection['minimum_spoof_score']:.10f}"
    )

    print(
        f"Class Separation Margin: "
        f"{selection['class_separation_margin']:.10f}"
    )

    print(
        f"Perfect Class Separation: "
        f"{selection['perfect_class_separation']}"
    )

    print(
        f"Optimization Method: "
        f"{selection['optimization_method']}"
    )

    print("Default Threshold: 0.5000000000")

    print(
        f"Empirical EER Threshold: "
        f"{selection['empirical_eer_threshold']:.10f}"
    )

    print(
        f"Selected Threshold: "
        f"{threshold:.10f}"
    )

    print_metrics(
        default_metrics,
        optimized_metrics,
    )

    prediction_path = save_predictions(
        predictions["recording_predictions"],
        threshold,
    )

    save_score_distribution(
        labels,
        scores,
        threshold,
    )

    save_threshold_curve(
        labels,
        scores,
        threshold,
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    configuration = {
        "architecture": ARCHITECTURE,
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": bundle[
            "checkpoint_sha256"
        ],
        "normalization_sha256": bundle[
            "normalization_sha256"
        ],
        "dataset_split": "dev",
        "development_recordings": predictions[
            "recording_count"
        ],
        "development_spectrograms": predictions[
            "segment_count"
        ],
        "recording_aggregation": (
            "mean_segment_sigmoid"
        ),
        "default_threshold": 0.5,
        **selection,
        "default_metrics": default_metrics,
        "optimized_metrics": optimized_metrics,
        "bonafide_score_statistics": summarize_scores(
            scores[labels == 0]
        ),
        "spoof_score_statistics": summarize_scores(
            scores[labels == 1]
        ),
        "inference_seconds": predictions[
            "inference_seconds"
        ],
        "total_prediction_seconds": predictions[
            "total_prediction_seconds"
        ],
        "optimization_seconds": elapsed,
        "evaluation_partition_used": False,
    }

    temporary_path = (
        THRESHOLD_PATH.with_suffix(".tmp")
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            configuration,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_path.replace(
        THRESHOLD_PATH
    )

    print(
        f"Model Inference Duration: "
        f"{predictions['inference_seconds']:.3f}s"
    )

    print(
        f"Average Inference Per Segment: "
        f"{predictions['average_inference_ms_per_segment']:.4f}ms"
    )

    print(
        f"Total Optimization Duration: "
        f"{elapsed:.3f}s"
    )

    print(f"Prediction Report: {prediction_path}")
    print(f"Threshold Configuration: {THRESHOLD_PATH}")
    print("Audio Threshold Optimization: COMPLETED")


if __name__ == "__main__":
    main()