import argparse
import hashlib
import json
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from ml.audio.metrics import calculate_audio_metrics

from ml.audio_v2.config import REPORT_DIR

from ml.audio_v2.inference import (
    load_frozen_model,
    predict_evaluation,
)


OUTPUT_DIR = REPORT_DIR / "evaluation"

ATTACKS = tuple(
    f"A{index:02d}"
    for index in range(7, 20)
)


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def write_json(path, content):
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            content,
            indent=4,
            allow_nan=False,
        )
    )

    temporary.replace(path)


def save_figure(figure, filename):
    figure.tight_layout()

    figure.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)


def calculate_metrics(frame, threshold):
    labels = frame["label"].to_numpy(
        dtype=np.int64
    )

    scores = frame["spoof_score"].to_numpy(
        dtype=np.float64
    )

    predictions = (
        scores >= threshold
    ).astype(np.int64)

    if not np.array_equal(
        predictions,
        frame["prediction"].to_numpy(
            dtype=np.int64
        ),
    ):
        raise RuntimeError(
            "Frozen threshold prediction mismatch."
        )

    metrics = calculate_audio_metrics(
        labels,
        scores,
        threshold=threshold,
    )

    metrics = {
        key: value.item()
        if isinstance(value, np.generic)
        else value
        for key, value in metrics.items()
    }

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    metrics.update(
        {
            "threshold": float(threshold),
            "average_precision": float(
                average_precision_score(
                    labels,
                    scores,
                )
            ),
            "false_positive_rate": float(
                fp / (fp + tn)
            ),
            "false_negative_rate": float(
                fn / (fn + tp)
            ),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
            "recordings": len(frame),
        }
    )

    return metrics


def calculate_attack_results(frame, threshold):
    bonafide = frame[
        frame["label"] == 0
    ]

    results = []

    for attack in ATTACKS:
        spoof = frame[
            (frame["label"] == 1)
            & (frame["attack_id"] == attack)
        ]

        if len(spoof) != 4914:
            raise RuntimeError(
                f"Unexpected attack count: {attack}"
            )

        subset = pd.concat(
            [bonafide, spoof],
            ignore_index=True,
        )

        metrics = calculate_metrics(
            subset,
            threshold,
        )

        results.append(
            {
                "attack_id": attack,
                "bonafide_recordings": len(bonafide),
                "spoof_recordings": len(spoof),
                "detected_spoofs": metrics[
                    "true_positives"
                ],
                "missed_spoofs": metrics[
                    "false_negatives"
                ],
                "spoof_recall": metrics["recall"],
                "false_negative_rate": metrics[
                    "false_negative_rate"
                ],
                "specificity": metrics["specificity"],
                "balanced_accuracy": metrics[
                    "balanced_accuracy"
                ],
                "precision": metrics["precision"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "eer": metrics["eer"],
                "mean_spoof_score": float(
                    spoof["spoof_score"].mean()
                ),
                "median_spoof_score": float(
                    spoof["spoof_score"].median()
                ),
            }
        )

    return pd.DataFrame(results)


def plot_confusion_matrix(frame):
    matrix = confusion_matrix(
        frame["label"],
        frame["prediction"],
        labels=[0, 1],
    )

    figure, axis = plt.subplots(
        figsize=(7, 6)
    )

    image = axis.imshow(
        matrix,
        cmap="Blues",
    )

    figure.colorbar(image, ax=axis)

    for row in range(2):
        for column in range(2):
            value = matrix[row, column]

            axis.text(
                column,
                row,
                f"{value:,}",
                ha="center",
                va="center",
                fontsize=15,
                color=(
                    "white"
                    if value > matrix.max() / 2
                    else "black"
                ),
            )

    axis.set_xticks(
        [0, 1],
        ["Bonafide", "Spoof"],
    )

    axis.set_yticks(
        [0, 1],
        ["Bonafide", "Spoof"],
    )

    axis.set_xlabel("Predicted class")
    axis.set_ylabel("Actual class")

    axis.set_title(
        "Audio V2 Evaluation Confusion Matrix"
    )

    save_figure(
        figure,
        "confusion_matrix.png",
    )


def plot_roc(frame, metrics):
    fpr, tpr, _ = roc_curve(
        frame["label"],
        frame["spoof_score"],
    )

    figure, axis = plt.subplots(
        figsize=(8, 6)
    )

    axis.plot(
        fpr,
        tpr,
        linewidth=2,
        label=(
            f"ROC-AUC = "
            f"{metrics['roc_auc']:.4f}"
        ),
    )

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
    )

    axis.scatter(
        metrics["false_positive_rate"],
        metrics["recall"],
        color="red",
        s=65,
        label="Frozen operating point",
        zorder=5,
    )

    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("Audio V2 ROC Curve")
    axis.legend()
    axis.grid(alpha=0.25)

    save_figure(
        figure,
        "roc_curve.png",
    )


def plot_precision_recall(frame, metrics):
    precision, recall, _ = (
        precision_recall_curve(
            frame["label"],
            frame["spoof_score"],
        )
    )

    figure, axis = plt.subplots(
        figsize=(8, 6)
    )

    axis.plot(
        recall,
        precision,
        linewidth=2,
        label=(
            f"Average precision = "
            f"{metrics['average_precision']:.4f}"
        ),
    )

    axis.scatter(
        metrics["recall"],
        metrics["precision"],
        color="red",
        s=65,
        label="Frozen operating point",
    )

    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")

    axis.set_title(
        "Audio V2 Precision-Recall Curve"
    )

    axis.legend()
    axis.grid(alpha=0.25)

    save_figure(
        figure,
        "precision_recall_curve.png",
    )


def plot_attack_recall(results):
    figure, axis = plt.subplots(
        figsize=(12, 6)
    )

    recall = (
        results["spoof_recall"] * 100
    )

    bars = axis.bar(
        results["attack_id"],
        recall,
        color="#2563eb",
    )

    axis.bar_label(
        bars,
        fmt="%.1f",
        fontsize=8,
        padding=3,
    )

    axis.set_ylim(0, 110)
    axis.set_xlabel("Unseen attack type")
    axis.set_ylabel("Spoof recall (%)")

    axis.set_title(
        "Audio V2 Attack-Wise Detection Recall"
    )

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    save_figure(
        figure,
        "attack_recall.png",
    )


def plot_attack_eer(results):
    figure, axis = plt.subplots(
        figsize=(12, 6)
    )

    bars = axis.bar(
        results["attack_id"],
        results["eer"] * 100,
        color="#d97706",
    )

    axis.bar_label(
        bars,
        fmt="%.2f",
        fontsize=8,
        padding=3,
    )

    axis.set_ylim(
        0,
        max(
            5,
            results["eer"].max() * 120,
        ),
    )

    axis.set_xlabel("Unseen attack type")
    axis.set_ylabel("Equal error rate (%)")

    axis.set_title(
        "Audio V2 Attack-Wise Equal Error Rate"
    )

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    save_figure(
        figure,
        "attack_eer.png",
    )


def plot_score_distribution(frame, threshold):
    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    epsilon = 1e-8

    for label, name, color in (
        (0, "Bonafide", "#2563eb"),
        (1, "Spoof", "#dc2626"),
    ):
        scores = frame.loc[
            frame["label"] == label,
            "spoof_score",
        ].to_numpy(dtype=np.float64)

        scores = np.clip(
            scores,
            epsilon,
            1 - epsilon,
        )

        log_odds = np.log10(
            scores / (1 - scores)
        )

        axis.hist(
            log_odds,
            bins=np.linspace(-8, 8, 100).tolist(),
            density=True,
            alpha=0.5,
            color=color,
            label=name,
        )

    threshold_log_odds = np.log10(
        threshold / (1 - threshold)
    )

    axis.axvline(
        threshold_log_odds,
        color="black",
        linestyle="--",
        label="Frozen threshold",
    )

    axis.set_xlabel(
        "Log10 score odds"
    )

    axis.set_ylabel("Density")

    axis.set_title(
        "Audio V2 Evaluation Score Distribution"
    )

    axis.legend()
    axis.grid(alpha=0.2)

    save_figure(
        figure,
        "score_distribution.png",
    )


def plot_attack_errors(results):
    figure, axis = plt.subplots(
        figsize=(12, 6)
    )

    axis.bar(
        results["attack_id"],
        results["detected_spoofs"],
        label="Detected",
        color="#2563eb",
    )

    axis.bar(
        results["attack_id"],
        results["missed_spoofs"],
        bottom=results["detected_spoofs"],
        label="Missed",
        color="#dc2626",
    )

    axis.set_xlabel("Unseen attack type")
    axis.set_ylabel("Spoof recordings")

    axis.set_title(
        "Audio V2 Detected and Missed Spoofs"
    )

    axis.legend()

    save_figure(
        figure,
        "attack_detection_errors.png",
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        raise ValueError("Invalid batch size.")

    started = time.perf_counter()

    summary_path = OUTPUT_DIR / "test_results.json"

    if summary_path.exists():
        raise FileExistsError(
            "Evaluation results already exist."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    bundle = load_frozen_model(args.device)

    configuration = bundle["configuration"]

    threshold = float(
        configuration["threshold"]
    )

    threshold_path = (
        REPORT_DIR
        / "calibration/threshold_config.json"
    )

    threshold_hash = file_hash(
        threshold_path
    )

    print("=" * 76)
    print("DeepTrace AI - Audio V2 Benchmark Evaluation")
    print("=" * 76)
    print(f"Device: {bundle['device']}")
    print(f"Architecture: {configuration['architecture']}")
    print(f"Representation: {configuration['representation']}")
    print(f"Model Parameters: {bundle['parameter_count']:,}")
    print(f"Best Epoch: {configuration['best_epoch']}")
    print(f"Frozen Threshold: {threshold:.17g}")
    print("Evaluation Recordings: 71,237")
    print("Evaluation Segments: 91,386")
    print("Unseen Attack Types: 13")
    print("Normalization Refitting: Disabled")
    print("Threshold Optimization: Disabled")
    print("=" * 76)

    result = predict_evaluation(
        bundle,
        batch_size=args.batch_size,
        num_workers=0,
    )

    recordings = result[
        "recording_predictions"
    ]

    segments = result[
        "segment_predictions"
    ]

    metrics = calculate_metrics(
        recordings,
        threshold,
    )

    attacks = calculate_attack_results(
        recordings,
        threshold,
    )

    if int(
        attacks["detected_spoofs"].sum()
    ) != metrics["true_positives"]:
        raise RuntimeError(
            "Attack-level detection count mismatch."
        )

    if int(
        attacks["missed_spoofs"].sum()
    ) != metrics["false_negatives"]:
        raise RuntimeError(
            "Attack-level error count mismatch."
        )

    recordings.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
    )

    segments.to_csv(
        OUTPUT_DIR / "test_segment_predictions.csv",
        index=False,
    )

    attacks.to_csv(
        OUTPUT_DIR / "test_attack_results.csv",
        index=False,
    )

    report = classification_report(
        recordings["label"],
        recordings["prediction"],
        labels=[0, 1],
        target_names=["Bonafide", "Spoof"],
        digits=6,
        zero_division=0,
    )

    if not isinstance(report, str):
        raise TypeError("Expected a textual classification report.")

    (OUTPUT_DIR / "classification_report.txt").write_text(report)

    plot_confusion_matrix(recordings)

    plot_roc(
        recordings,
        metrics,
    )

    plot_precision_recall(
        recordings,
        metrics,
    )

    plot_attack_recall(attacks)
    plot_attack_eer(attacks)

    plot_score_distribution(
        recordings,
        threshold,
    )

    plot_attack_errors(attacks)

    if file_hash(
        threshold_path
    ) != threshold_hash:
        raise RuntimeError(
            "Frozen threshold configuration changed."
        )

    worst_attack = attacks.iloc[int(attacks["spoof_recall"].to_numpy(dtype=np.float64).argmin())]

    best_attack = attacks.iloc[int(attacks["spoof_recall"].to_numpy(dtype=np.float64).argmax())]

    summary = {
        "model_version": "audio_v2",
        "architecture": configuration["architecture"],
        "representation": "lfcc",
        "experiment": "lfcc_standard",
        "best_epoch": configuration["best_epoch"],
        "model_parameters": bundle["parameter_count"],
        "dataset": "ASVspoof 2019 LA",
        "partition": "eval",
        "device": result["device"],
        "batch_size": args.batch_size,
        "recordings": result["recordings"],
        "segments": result["segments"],
        "bonafide_recordings": 7355,
        "spoof_recordings": 63882,
        "unseen_attack_types": list(ATTACKS),
        "threshold": threshold,
        "threshold_policy": configuration[
            "threshold_policy"
        ],
        "metrics": metrics,
        "mean_attack_recall": float(
            attacks["spoof_recall"].mean()
        ),
        "mean_attack_eer": float(
            attacks["eer"].mean()
        ),
        "best_attack": str(
            best_attack["attack_id"]
        ),
        "best_attack_recall": float(
            best_attack["spoof_recall"]
        ),
        "worst_attack": str(
            worst_attack["attack_id"]
        ),
        "worst_attack_recall": float(
            worst_attack["spoof_recall"]
        ),
        "checkpoint_sha256": result[
            "checkpoint_sha256"
        ],
        "normalization_sha256": result[
            "normalization_sha256"
        ],
        "threshold_config_sha256": threshold_hash,
        "threshold_frozen": True,
        "threshold_optimized_on_evaluation": False,
        "normalization_refitted": False,
        "evaluation_partition_used": True,
        "repeated_benchmark_evaluation": True,
        "inference_duration_seconds": result[
            "inference_duration_seconds"
        ],
        "segments_per_second": result[
            "segments_per_second"
        ],
        "total_duration_seconds": (
            time.perf_counter() - started
        ),
        "status": "completed",
    }

    write_json(
        summary_path,
        summary,
    )

    print("\n" + "=" * 76)
    print("Audio V2 - Overall Evaluation Results")
    print("=" * 76)

    for key, name in (
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Balanced Accuracy"),
        ("precision", "Precision"),
        ("recall", "Spoof Recall"),
        ("specificity", "Specificity"),
        ("f1", "F1-Score"),
        ("roc_auc", "ROC-AUC"),
        ("average_precision", "Average Precision"),
        ("eer", "Equal Error Rate"),
        ("false_positive_rate", "False Positive Rate"),
        ("false_negative_rate", "False Negative Rate"),
    ):
        print(
            f"{name}: {metrics[key] * 100:.6f}%"
        )

    print(f"True Negatives: {metrics['true_negatives']:,}")
    print(f"False Positives: {metrics['false_positives']:,}")
    print(f"False Negatives: {metrics['false_negatives']:,}")
    print(f"True Positives: {metrics['true_positives']:,}")

    print("\nAttack-Wise Evaluation Results\n")

    display = attacks[
        [
            "attack_id",
            "spoof_recordings",
            "detected_spoofs",
            "missed_spoofs",
            "spoof_recall",
            "eer",
            "roc_auc",
        ]
    ].copy()

    for column in (
        "spoof_recall",
        "eer",
        "roc_auc",
    ):
        display[column] *= 100

    print(
        display.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        )
    )

    print("\n" + "=" * 76)
    print(f"Frozen Threshold: {threshold:.17g}")
    print(f"Best Attack: {summary['best_attack']}")
    print(f"Worst Attack: {summary['worst_attack']}")
    print(f"Inference Duration: {summary['inference_duration_seconds']:.3f}s")
    print(f"Total Duration: {summary['total_duration_seconds']:.3f}s")
    print(f"Throughput: {summary['segments_per_second']:.2f} segments/s")
    print("Threshold Modified: False")
    print("Normalization Refitted: False")
    print(f"Output Directory: {OUTPUT_DIR}")
    print("Audio V2 Benchmark Evaluation: COMPLETED")


if __name__ == "__main__":
    main()