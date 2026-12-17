import argparse
import csv
import json
import time

from collections import Counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from scipy.stats import norm

from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_curve,
    det_curve,
)

from ml.audio.config import (
    REPORT_DIR,
    BATCH_SIZE,
    FEATURE_MANIFESTS,
)

from ml.audio.inference import (
    ARCHITECTURE,
    load_audio_model,
    predict_dataset,
    get_file_hash,
)

from ml.audio.metrics import (
    calculate_audio_metrics,
)


THRESHOLD_PATH = (
    REPORT_DIR / "threshold_config.json"
)

EXPECTED_RECORDINGS = 71237
EXPECTED_SEGMENTS = 91386

EXPECTED_ATTACKS = {
    f"A{index:02d}"
    for index in range(7, 20)
}


def load_threshold(bundle):
    if not THRESHOLD_PATH.is_file():
        raise FileNotFoundError(
            "Audio threshold configuration not found."
        )

    with THRESHOLD_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        configuration = json.load(file)

    checkpoint = bundle["checkpoint"]

    if configuration["architecture"] != ARCHITECTURE:
        raise RuntimeError(
            "Threshold architecture mismatch."
        )

    if configuration["dataset_split"] != "dev":
        raise RuntimeError(
            "Threshold must originate from development data."
        )

    if configuration["evaluation_partition_used"] is not False:
        raise RuntimeError(
            "Evaluation partition was used for threshold selection."
        )

    if configuration["checkpoint_epoch"] != checkpoint["epoch"]:
        raise RuntimeError(
            "Threshold checkpoint epoch mismatch."
        )

    if (
        configuration["checkpoint_sha256"]
        != bundle["checkpoint_sha256"]
    ):
        raise RuntimeError(
            "Threshold checkpoint fingerprint mismatch."
        )

    if (
        configuration["normalization_sha256"]
        != bundle["normalization_sha256"]
    ):
        raise RuntimeError(
            "Threshold normalization fingerprint mismatch."
        )

    if (
        configuration["recording_aggregation"]
        != checkpoint["recording_aggregation"]
    ):
        raise RuntimeError(
            "Threshold recording aggregation mismatch."
        )

    threshold = float(
        configuration["optimal_threshold"]
    )

    if not np.isfinite(threshold):
        raise ValueError(
            "Non-finite classification threshold."
        )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Classification threshold outside valid range."
        )

    return threshold, configuration


def verify_evaluation_predictions(result):
    if result["split"] != "eval":
        raise RuntimeError(
            "Incorrect evaluation partition."
        )

    if result["recording_count"] != EXPECTED_RECORDINGS:
        raise RuntimeError(
            "Unexpected evaluation recording count."
        )

    if result["segment_count"] != EXPECTED_SEGMENTS:
        raise RuntimeError(
            "Unexpected evaluation segment count."
        )

    predictions = result[
        "recording_predictions"
    ]

    labels = result[
        "recording_labels"
    ]

    scores = result[
        "recording_scores"
    ]

    if len(predictions) != len(labels):
        raise RuntimeError(
            "Recording prediction count mismatch."
        )

    if labels.shape != scores.shape:
        raise RuntimeError(
            "Evaluation label and score dimensions differ."
        )

    if not np.isfinite(scores).all():
        raise RuntimeError(
            "Non-finite evaluation scores."
        )

    if np.any(scores < 0) or np.any(scores > 1):
        raise RuntimeError(
            "Evaluation score outside valid range."
        )

    counts = Counter(
        int(label)
        for label in labels
    )

    if dict(counts) != {
        0: 7355,
        1: 63882,
    }:
        raise RuntimeError(
            "Unexpected evaluation class distribution."
        )

    audio_ids = {
        record["audio_id"]
        for record in predictions
    }

    if len(audio_ids) != EXPECTED_RECORDINGS:
        raise RuntimeError(
            "Duplicate evaluation recording identifiers."
        )

    attack_counts = Counter(
        record["attack_id"]
        for record in predictions
        if record["label"] == 1
    )

    if set(attack_counts) != EXPECTED_ATTACKS:
        raise RuntimeError(
            "Unexpected evaluation attack categories."
        )

    if any(
        count != 4914
        for count in attack_counts.values()
    ):
        raise RuntimeError(
            "Unexpected attack category distribution."
        )

    print("Evaluation Coverage Verification: PASSED")
    print("Evaluation Class Distribution: PASSED")
    print("Unseen Attack Distribution: PASSED")


def evaluate_metrics(labels, scores, threshold):
    metrics = calculate_audio_metrics(
        labels,
        scores,
        threshold=threshold,
    )

    metrics["average_precision"] = float(
        average_precision_score(
            labels,
            scores,
        )
    )

    metrics["threshold"] = float(threshold)

    metrics["bonafide_rejection_rate"] = (
        1.0 - metrics["specificity"]
    )

    metrics["spoof_acceptance_rate"] = (
        1.0 - metrics["recall"]
    )

    metrics["correct_recordings"] = (
        metrics["true_negatives"]
        + metrics["true_positives"]
    )

    metrics["incorrect_recordings"] = (
        metrics["false_positives"]
        + metrics["false_negatives"]
    )

    return metrics


def evaluate_attacks(predictions, threshold):
    labels = np.asarray(
        [
            record["label"]
            for record in predictions
        ],
        dtype=np.int64,
    )

    scores = np.asarray(
        [
            record["fake_score"]
            for record in predictions
        ],
        dtype=np.float64,
    )

    attacks = np.asarray(
        [
            record["attack_id"]
            for record in predictions
        ]
    )

    bonafide_mask = labels == 0

    results = []

    for attack in sorted(EXPECTED_ATTACKS):
        attack_mask = (
            (labels == 1)
            & (attacks == attack)
        )

        combined_mask = (
            bonafide_mask | attack_mask
        )

        attack_scores = scores[
            attack_mask
        ]

        attack_metrics = evaluate_metrics(
            labels[combined_mask],
            scores[combined_mask],
            threshold,
        )

        detected = int(
            np.sum(
                attack_scores >= threshold
            )
        )

        missed = int(
            len(attack_scores) - detected
        )

        results.append(
            {
                "attack_id": attack,
                "spoof_recordings": int(
                    len(attack_scores)
                ),
                "bonafide_reference_recordings": int(
                    bonafide_mask.sum()
                ),
                "detected_spoof_recordings": detected,
                "missed_spoof_recordings": missed,
                "detection_rate": float(
                    detected / len(attack_scores)
                ),
                "spoof_acceptance_rate": float(
                    missed / len(attack_scores)
                ),
                "mean_fake_score": float(
                    attack_scores.mean()
                ),
                "median_fake_score": float(
                    np.median(attack_scores)
                ),
                "minimum_fake_score": float(
                    attack_scores.min()
                ),
                "maximum_fake_score": float(
                    attack_scores.max()
                ),
                "eer": attack_metrics["eer"],
                "roc_auc": attack_metrics["roc_auc"],
                "balanced_accuracy": (
                    attack_metrics["balanced_accuracy"]
                ),
            }
        )

    return results


def write_csv(path, rows):
    if not rows:
        raise ValueError(
            "Cannot write an empty CSV report."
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


def save_recording_predictions(
    predictions,
    threshold,
):
    rows = []

    for record in predictions:
        score = record["fake_score"]

        predicted_class = int(
            score >= threshold
        )

        default_class = int(
            score >= 0.5
        )

        rows.append(
            {
                **record,
                "real_score": 1.0 - score,
                "threshold": threshold,
                "predicted_class": predicted_class,
                "prediction": (
                    "Spoof"
                    if predicted_class == 1
                    else "Bonafide"
                ),
                "correct": int(
                    predicted_class == record["label"]
                ),
                "default_prediction": default_class,
                "default_correct": int(
                    default_class == record["label"]
                ),
            }
        )

    write_csv(
        REPORT_DIR / "test_predictions.csv",
        rows,
    )


def save_segment_predictions(scores):
    manifest_path = FEATURE_MANIFESTS[
        "eval"
    ]

    with manifest_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        records = list(
            csv.DictReader(file)
        )

    if len(records) != len(scores):
        raise RuntimeError(
            "Segment prediction coverage mismatch."
        )

    rows = []

    for index, record in enumerate(records):
        if int(record["feature_index"]) != index:
            raise RuntimeError(
                "Segment prediction index mismatch."
            )

        score = float(
            scores[index]
        )

        rows.append(
            {
                "audio_id": record["audio_id"],
                "speaker_id": record["speaker_id"],
                "attack_id": record["attack_id"],
                "recording_label": int(
                    record["label"]
                ),
                "feature_index": index,
                "segment_index": int(
                    record["segment_index"]
                ),
                "start_seconds": float(
                    record["start_seconds"]
                ),
                "end_seconds": float(
                    record["end_seconds"]
                ),
                "valid_samples": int(
                    record["valid_samples"]
                ),
                "padded_samples": int(
                    record["padded_samples"]
                ),
                "fake_score": score,
                "real_score": 1.0 - score,
            }
        )

    write_csv(
        REPORT_DIR / "test_segment_predictions.csv",
        rows,
    )


def save_confusion_matrix(
    labels,
    scores,
    threshold,
):
    predictions = (
        scores >= threshold
    ).astype(np.int64)

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    )

    figure, axis = plt.subplots(
        figsize=(7, 6)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[
            "Bonafide",
            "Spoof",
        ],
    )

    display.plot(
        ax=axis,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )

    axis.set_title(
        "Audio Evaluation Confusion Matrix"
    )

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR
        / "test_confusion_matrix.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_roc_curve(
    labels,
    scores,
    metrics,
):
    fpr, tpr, _ = roc_curve(
        labels,
        scores,
        pos_label=1,
        drop_intermediate=False,
    )

    figure, axis = plt.subplots(
        figsize=(7, 7)
    )

    axis.plot(
        fpr,
        tpr,
        linewidth=2,
        color="#275dad",
        label=(
            f"Audio CNN "
            f"(AUC = {metrics['roc_auc']:.4f})"
        ),
    )

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="#888888",
        label="Random classifier",
    )

    axis.scatter(
        metrics["bonafide_rejection_rate"],
        metrics["recall"],
        color="#c94b50",
        s=55,
        label="Frozen operating threshold",
        zorder=5,
    )

    axis.set_title(
        "Held-Out Audio ROC Curve"
    )

    axis.set_xlabel(
        "False Positive Rate"
    )

    axis.set_ylabel(
        "True Positive Rate"
    )

    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right")

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR / "test_roc_curve.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_precision_recall_curve(
    labels,
    scores,
    metrics,
):
    precision, recall, _ = precision_recall_curve(
        labels,
        scores,
        pos_label=1,
    )

    figure, axis = plt.subplots(
        figsize=(8, 6)
    )

    axis.plot(
        recall,
        precision,
        color="#275dad",
        linewidth=2,
        label=(
            f"Audio CNN "
            f"(AP = {metrics['average_precision']:.4f})"
        ),
    )

    axis.axhline(
        float(np.mean(labels)),
        linestyle="--",
        color="#888888",
        label="Class prevalence baseline",
    )

    axis.scatter(
        metrics["recall"],
        metrics["precision"],
        color="#c94b50",
        s=55,
        label="Frozen operating threshold",
        zorder=5,
    )

    axis.set_title(
        "Held-Out Audio Precision-Recall Curve"
    )

    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.25)
    axis.legend(loc="lower left")

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR
        / "test_precision_recall_curve.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_det_curve(
    labels,
    scores,
    metrics,
):
    fpr, fnr, _ = det_curve(
        labels,
        scores,
        pos_label=1,
    )

    epsilon = 1e-5

    x_values = norm.ppf(
        np.clip(
            fpr,
            epsilon,
            1.0 - epsilon,
        )
    )

    y_values = norm.ppf(
        np.clip(
            fnr,
            epsilon,
            1.0 - epsilon,
        )
    )

    figure, axis = plt.subplots(
        figsize=(8, 7)
    )

    axis.plot(
        x_values,
        y_values,
        linewidth=2,
        color="#275dad",
        label=(
            f"Audio CNN "
            f"(EER = {metrics['eer'] * 100:.4f}%)"
        ),
    )

    operating_x = float(
        norm.ppf(
            np.clip(
                metrics["bonafide_rejection_rate"],
                epsilon,
                1.0 - epsilon,
            )
        )
    )

    operating_y = float(
        norm.ppf(
            np.clip(
                metrics["spoof_acceptance_rate"],
                epsilon,
                1.0 - epsilon,
            )
        )
    )

    axis.scatter(
        operating_x,
        operating_y,
        color="#c94b50",
        s=55,
        label="Frozen operating threshold",
        zorder=5,
    )

    eer_position = float(
        norm.ppf(
            np.clip(
                metrics["eer"],
                epsilon,
                1.0 - epsilon,
            )
        )
    )

    axis.scatter(
        eer_position,
        eer_position,
        marker="x",
        color="#238b68",
        s=65,
        label="Interpolated EER",
        zorder=5,
    )

    probabilities = np.asarray(
        [
            0.0001,
            0.001,
            0.01,
            0.05,
            0.1,
            0.2,
            0.5,
            0.8,
            0.95,
            0.99,
            0.999,
        ],
        dtype=np.float64,
    )

    positions = norm.ppf(
        probabilities
    ).tolist()

    tick_labels = [
        f"{value * 100:g}%"
        for value in probabilities
    ]

    axis.set_xticks(positions)
    axis.set_yticks(positions)

    axis.set_xticklabels(
        tick_labels,
        rotation=45,
    )

    axis.set_yticklabels(
        tick_labels
    )

    lower = float(
        norm.ppf(epsilon)
    )

    upper = float(
        norm.ppf(1.0 - epsilon)
    )

    axis.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color="#888888",
        alpha=0.6,
        label="Equal error reference",
    )

    axis.set_xlim(lower, upper)
    axis.set_ylim(lower, upper)

    axis.set_xlabel(
        "Bona fide Rejection Rate"
    )

    axis.set_ylabel(
        "Spoof Acceptance Rate"
    )

    axis.set_title(
        "Audio Detection Error Tradeoff Curve"
    )

    axis.grid(alpha=0.25)
    axis.legend(loc="best")

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR / "test_det_curve.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)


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
        label="Bonafide",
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
        threshold,
        color="#275dad",
        linestyle="--",
        linewidth=2,
        label=f"Frozen threshold: {threshold:.6f}",
    )

    axis.set_title(
        "Held-Out Audio Score Distribution"
    )

    axis.set_xlabel(
        "Recording-Level Fake Score"
    )

    axis.set_ylabel("Density")
    axis.set_xlim(0, 1)
    axis.grid(alpha=0.25)
    axis.legend()

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR
        / "test_score_distribution.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_attack_plots(attack_results):
    attacks = [
        record["attack_id"]
        for record in attack_results
    ]

    detection_rates = [
        record["detection_rate"] * 100
        for record in attack_results
    ]

    eer_values = [
        record["eer"] * 100
        for record in attack_results
    ]

    figure, axis = plt.subplots(
        figsize=(12, 6)
    )

    bars = axis.bar(
        attacks,
        detection_rates,
        color="#275dad",
    )

    axis.bar_label(
        bars,
        fmt="%.1f%%",
        padding=3,
        fontsize=9,
    )

    axis.set_ylim(0, 110)

    axis.set_title(
        "Unseen Attack Detection Rates"
    )

    axis.set_xlabel(
        "ASVspoof Attack Category"
    )

    axis.set_ylabel(
        "Spoof Detection Rate (%)"
    )

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR
        / "test_attack_detection_rates.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)

    figure, axis = plt.subplots(
        figsize=(12, 6)
    )

    bars = axis.bar(
        attacks,
        eer_values,
        color="#c46c52",
    )

    axis.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3,
        fontsize=9,
    )

    axis.set_ylim(
        0,
        max(
            1.0,
            max(eer_values) * 1.15,
        ),
    )

    axis.set_title(
        "Attack-Wise Equal Error Rate"
    )

    axis.set_xlabel(
        "ASVspoof Attack Category"
    )

    axis.set_ylabel("EER (%)")

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR
        / "test_attack_eer.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_classification_report(
    labels,
    scores,
    threshold,
):
    predictions = (
        scores >= threshold
    ).astype(np.int64)

    report = classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=[
            "Bonafide",
            "Spoof",
        ],
        digits=6,
        zero_division=0,
    )

    if not isinstance(report, str):
        raise TypeError(
            "Expected a textual classification report."
        )

    path = (
        REPORT_DIR
        / "test_classification_report.txt"
    )

    path.write_text(
        report,
        encoding="utf-8",
    )

    return report


def print_metric_comparison(
    default_metrics,
    optimized_metrics,
):
    print("=" * 78)

    print(
        f"{'Metric':<30}"
        f"{'Default':>22}"
        f"{'Frozen Threshold':>24}"
    )

    print("-" * 78)

    metric_names = (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
        "average_precision",
        "eer",
        "bonafide_rejection_rate",
        "spoof_acceptance_rate",
    )

    for key in metric_names:
        name = (
            "EER"
            if key == "eer"
            else key.replace("_", " ").title()
        )

        print(
            f"{name:<30}"
            f"{default_metrics[key] * 100:>21.4f}%"
            f"{optimized_metrics[key] * 100:>23.4f}%"
        )

    for key in (
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
        "correct_recordings",
        "incorrect_recordings",
    ):
        print(
            f"{key.replace('_', ' ').title():<30}"
            f"{default_metrics[key]:>22}"
            f"{optimized_metrics[key]:>24}"
        )

    print("=" * 78)


def print_attack_results(results):
    print("=" * 92)
    print("Unseen Attack Category Evaluation")
    print("=" * 92)

    print(
        f"{'Attack':<10}"
        f"{'Total':>12}"
        f"{'Detected':>12}"
        f"{'Missed':>12}"
        f"{'Detection':>15}"
        f"{'EER':>15}"
        f"{'ROC-AUC':>15}"
    )

    print("-" * 92)

    for record in results:
        print(
            f"{record['attack_id']:<10}"
            f"{record['spoof_recordings']:>12}"
            f"{record['detected_spoof_recordings']:>12}"
            f"{record['missed_spoof_recordings']:>12}"
            f"{record['detection_rate'] * 100:>14.4f}%"
            f"{record['eer'] * 100:>14.4f}%"
            f"{record['roc_auc'] * 100:>14.4f}%"
        )

    print("=" * 92)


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

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_path = (
        REPORT_DIR / "test_results.json"
    )

    if result_path.exists():
        raise FileExistsError(
            f"Evaluation report already exists: {result_path}"
        )

    bundle = load_audio_model()

    threshold, threshold_configuration = (
        load_threshold(bundle)
    )

    checkpoint = bundle["checkpoint"]

    print("DeepTrace AI - Final Audio Evaluation")
    print("=" * 78)
    print(f"Architecture: {ARCHITECTURE}")
    print(f"Device: {bundle['device']}")
    print(f"Checkpoint Epoch: {checkpoint['epoch']}")

    print(
        f"Checkpoint SHA256: "
        f"{bundle['checkpoint_sha256']}"
    )

    print(f"Frozen Threshold: {threshold:.10f}")
    print("Threshold Source: Development Partition")
    print("Dataset Partition: Official Evaluation")
    print("Recording Aggregation: Mean Segment Score")
    print("Model Updates: Disabled")
    print("Threshold Updates: Disabled")
    print("=" * 78)

    result = predict_dataset(
        bundle,
        split="eval",
        batch_size=args.batch_size,
    )

    verify_evaluation_predictions(
        result
    )

    labels = result[
        "recording_labels"
    ]

    scores = result[
        "recording_scores"
    ]

    predictions = result[
        "recording_predictions"
    ]

    default_metrics = evaluate_metrics(
        labels,
        scores,
        threshold=0.5,
    )

    optimized_metrics = evaluate_metrics(
        labels,
        scores,
        threshold=threshold,
    )

    attack_results = evaluate_attacks(
        predictions,
        threshold,
    )

    if sum(
        record["missed_spoof_recordings"]
        for record in attack_results
    ) != optimized_metrics["false_negatives"]:
        raise RuntimeError(
            "Attack-wise false negative count mismatch."
        )

    if sum(
        record["detected_spoof_recordings"]
        for record in attack_results
    ) != optimized_metrics["true_positives"]:
        raise RuntimeError(
            "Attack-wise true positive count mismatch."
        )

    print_metric_comparison(
        default_metrics,
        optimized_metrics,
    )

    print_attack_results(
        attack_results
    )

    save_recording_predictions(
        predictions,
        threshold,
    )

    save_segment_predictions(
        result["segment_scores"]
    )

    write_csv(
        REPORT_DIR
        / "test_attack_results.csv",
        attack_results,
    )

    save_confusion_matrix(
        labels,
        scores,
        threshold,
    )

    save_roc_curve(
        labels,
        scores,
        optimized_metrics,
    )

    save_precision_recall_curve(
        labels,
        scores,
        optimized_metrics,
    )

    save_det_curve(
        labels,
        scores,
        optimized_metrics,
    )

    save_score_distribution(
        labels,
        scores,
        threshold,
    )

    save_attack_plots(
        attack_results
    )

    classification_text = (
        save_classification_report(
            labels,
            scores,
            threshold,
        )
    )

    print("=" * 78)
    print("Recording-Level Classification Report")
    print("=" * 78)
    print(classification_text)

    elapsed = (
        time.perf_counter() - start_time
    )

    summary = {
        "dataset": "ASVspoof 2019 LA",
        "dataset_split": "eval",
        "architecture": ARCHITECTURE,
        "device": str(bundle["device"]),
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": (
            bundle["checkpoint_sha256"]
        ),
        "normalization_sha256": (
            bundle["normalization_sha256"]
        ),
        "threshold_configuration_sha256": (
            get_file_hash(THRESHOLD_PATH)
        ),
        "evaluation_manifest_sha256": (
            get_file_hash(
                FEATURE_MANIFESTS["eval"]
            )
        ),
        "threshold_source": "dev",
        "threshold_selection_method": (
            threshold_configuration[
                "optimization_method"
            ]
        ),
        "frozen_threshold": threshold,
        "recording_aggregation": (
            "mean_segment_sigmoid"
        ),
        "evaluation_recordings": (
            result["recording_count"]
        ),
        "evaluation_spectrograms": (
            result["segment_count"]
        ),
        "bonafide_recordings": 7355,
        "spoof_recordings": 63882,
        "unseen_attack_categories": sorted(
            EXPECTED_ATTACKS
        ),
        "default_metrics": default_metrics,
        "optimized_metrics": optimized_metrics,
        "attack_results": attack_results,
        "macro_attack_detection_rate": float(
            np.mean(
                [
                    record["detection_rate"]
                    for record in attack_results
                ]
            )
        ),
        "macro_attack_eer": float(
            np.mean(
                [
                    record["eer"]
                    for record in attack_results
                ]
            )
        ),
        "model_inference_seconds": (
            result["inference_seconds"]
        ),
        "total_prediction_seconds": (
            result["total_prediction_seconds"]
        ),
        "average_inference_ms_per_segment": (
            result["average_inference_ms_per_segment"]
        ),
        "total_evaluation_seconds": elapsed,
        "model_updated_during_evaluation": False,
        "threshold_updated_during_evaluation": False,
        "attack_eer_reference": (
            "Each spoof attack compared with all evaluation "
            "bonafide recordings"
        ),
        "segment_label_scope": (
            "Recording-level labels, not temporal manipulation annotations"
        ),
        "score_interpretation": (
            "Uncalibrated binary classification scores"
        ),
    }

    temporary_path = (
        result_path.with_suffix(".tmp")
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_path.replace(
        result_path
    )

    print("=" * 78)
    print("Final Audio Evaluation Summary")
    print("=" * 78)

    print(
        f"Evaluated Recordings: "
        f"{result['recording_count']}"
    )

    print(
        f"Evaluated Spectrograms: "
        f"{result['segment_count']}"
    )

    print(f"Unseen Attack Categories: {len(EXPECTED_ATTACKS)}")
    print(f"Frozen Threshold: {threshold:.10f}")

    print(
        f"Accuracy: "
        f"{optimized_metrics['accuracy'] * 100:.4f}%"
    )

    print(
        f"Balanced Accuracy: "
        f"{optimized_metrics['balanced_accuracy'] * 100:.4f}%"
    )

    print(
        f"Precision: "
        f"{optimized_metrics['precision'] * 100:.4f}%"
    )

    print(
        f"Recall: "
        f"{optimized_metrics['recall'] * 100:.4f}%"
    )

    print(
        f"Specificity: "
        f"{optimized_metrics['specificity'] * 100:.4f}%"
    )

    print(
        f"F1 Score: "
        f"{optimized_metrics['f1'] * 100:.4f}%"
    )

    print(
        f"ROC-AUC: "
        f"{optimized_metrics['roc_auc'] * 100:.4f}%"
    )

    print(
        f"Equal Error Rate: "
        f"{optimized_metrics['eer'] * 100:.4f}%"
    )

    print(
        f"Model Inference Duration: "
        f"{result['inference_seconds']:.3f}s"
    )

    print(
        f"Average Inference Per Segment: "
        f"{result['average_inference_ms_per_segment']:.4f}ms"
    )

    print(f"Total Evaluation Duration: {elapsed:.3f}s")
    print(f"Evaluation Report: {result_path}")
    print("Model Updates: NONE")
    print("Threshold Updates: NONE")
    print("Final Audio Evaluation: COMPLETED")


if __name__ == "__main__":
    main()