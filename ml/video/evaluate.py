import csv
import hashlib
import json
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)

from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.video.config import (
    ROOT,
    IMAGE_MODEL_PATH,
    BEST_MODEL_PATH,
    REPORT_DIR,
    SEQUENCE_LENGTH,
    FEATURE_DIM,
    BATCH_SIZE,
    NUM_WORKERS,
    SEED,
)

from ml.video.dataset import DeepfakeVideoDataset
from ml.video.model import create_model
from ml.utils.device import get_device
from ml.utils.metrics import calculate_metrics


ABLATION_REPEATS = 5


def get_file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def load_threshold_configuration(
    checkpoint,
    checkpoint_hash,
    encoder_hash,
):
    path = REPORT_DIR / "threshold_config.json"

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        configuration = json.load(file)

    if configuration["dataset_split"] != "validation":
        raise RuntimeError(
            "Thresholds must be selected using validation data."
        )

    if configuration["checkpoint_epoch"] != checkpoint["epoch"]:
        raise RuntimeError(
            "Checkpoint epoch mismatch."
        )

    if configuration["checkpoint_sha256"] != checkpoint_hash:
        raise RuntimeError(
            "Video checkpoint hash mismatch."
        )

    if configuration["encoder_checkpoint_sha256"] != encoder_hash:
        raise RuntimeError(
            "Spatial encoder hash mismatch."
        )

    temporal_threshold = float(
        configuration["temporal_classifier"]["optimal_threshold"]
    )

    baseline_threshold = float(
        configuration["spatial_baseline"]["optimal_threshold"]
    )

    for threshold in (
        temporal_threshold,
        baseline_threshold,
    ):
        if not np.isfinite(threshold):
            raise ValueError(
                "Non-finite classification threshold."
            )

        if not 0 <= threshold <= 1:
            raise ValueError(
                "Invalid classification threshold."
            )

    return temporal_threshold, baseline_threshold


def synchronize_device(device):
    if device.type == "mps":
        torch.mps.synchronize()

    elif device.type == "cuda":
        torch.cuda.synchronize()


def shuffle_temporal_features(features, generator):
    shuffled_sequences = []

    for sequence in features:
        indices = torch.randperm(
            sequence.shape[0],
            generator=generator,
        ).to(sequence.device)

        shuffled_sequences.append(
            sequence.index_select(
                0,
                indices,
            )
        )

    return torch.stack(
        shuffled_sequences,
        dim=0,
    )


def collect_predictions(
    model,
    loader,
    device,
    shuffle=False,
    seed=SEED,
):
    labels_list = []
    scores_list = []

    total_forward_time = 0.0

    generator = torch.Generator()
    generator.manual_seed(seed)

    model.eval()

    description = (
        "Shuffled Sequence Inference"
        if shuffle
        else "Ordered Sequence Inference"
    )

    with torch.inference_mode():
        for features, labels in tqdm(
            loader,
            desc=description,
        ):
            features = features.to(device)

            if shuffle:
                features = shuffle_temporal_features(
                    features,
                    generator,
                )

            synchronize_device(device)

            start_time = time.perf_counter()

            scores = torch.sigmoid(
                model(features)
            )

            synchronize_device(device)

            total_forward_time += (
                time.perf_counter() - start_time
            )

            labels_list.extend(
                labels.cpu().tolist()
            )

            scores_list.extend(
                scores.cpu().tolist()
            )

    labels = np.asarray(
        labels_list,
        dtype=np.int64,
    )

    scores = np.asarray(
        scores_list,
        dtype=np.float64,
    )

    if labels.size == 0:
        raise RuntimeError(
            "Empty evaluation dataset."
        )

    if not np.isfinite(scores).all():
        raise RuntimeError(
            "Invalid model prediction scores."
        )

    if np.any(scores < 0) or np.any(scores > 1):
        raise RuntimeError(
            "Prediction scores outside valid range."
        )

    return labels, scores, total_forward_time


def collect_spatial_baseline(dataset):
    labels = []
    scores = []

    for record in tqdm(
        dataset.records,
        desc="Spatial Baseline Inference",
    ):
        with np.load(
            ROOT / record["path"],
            allow_pickle=False,
        ) as data:
            frame_scores = data[
                "frame_fake_scores"
            ]

            if frame_scores.shape != (
                SEQUENCE_LENGTH,
            ):
                raise RuntimeError(
                    "Invalid frame score dimensions."
                )

            if not np.isfinite(frame_scores).all():
                raise RuntimeError(
                    "Invalid frame scores."
                )

            if np.any(frame_scores < 0) or np.any(frame_scores > 1):
                raise RuntimeError(
                    "Frame scores outside valid range."
                )

            scores.append(
                float(np.mean(frame_scores))
            )

        labels.append(
            int(record["label"])
        )

    return (
        np.asarray(labels, dtype=np.int64),
        np.asarray(scores, dtype=np.float64),
    )


def evaluate_classifier(labels, scores, threshold):
    metrics = calculate_metrics(
        labels,
        scores,
        threshold=threshold,
    )

    predictions = (
        scores >= threshold
    ).astype(np.int64)

    metrics["average_precision"] = float(
        average_precision_score(
            labels,
            scores,
        )
    )

    return {
        "threshold": threshold,
        "metrics": metrics,
        "predictions": predictions,
    }


def evaluate_categories(
    records,
    labels,
    predictions,
):
    categories = sorted(
        {
            record["category"]
            for record in records
        }
    )

    results = {}

    for category in categories:
        indices = np.asarray(
            [
                index
                for index, record in enumerate(records)
                if record["category"] == category
            ],
            dtype=np.int64,
        )

        actual = labels[indices]
        predicted = predictions[indices]

        correct = int(
            np.sum(actual == predicted)
        )

        total = int(indices.size)

        results[category] = {
            "total_videos": total,
            "correct_predictions": correct,
            "incorrect_predictions": total - correct,
            "recognition_rate": correct / total,
        }

    return results


def save_confusion_matrix(
    labels,
    predictions,
    title,
    filename,
):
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
        display_labels=["Real", "Fake"],
    )

    display.plot(
        ax=axis,
        cmap="Blues",
        colorbar=False,
        values_format="d",
    )

    axis.set_title(title)

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR / filename,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_roc_plot(
    labels,
    temporal_scores,
    baseline_scores,
    temporal_auc,
    baseline_auc,
):
    temporal_fpr, temporal_tpr, _ = roc_curve(
        labels,
        temporal_scores,
    )

    baseline_fpr, baseline_tpr, _ = roc_curve(
        labels,
        baseline_scores,
    )

    figure, axis = plt.subplots(
        figsize=(9, 7)
    )

    axis.plot(
        temporal_fpr,
        temporal_tpr,
        linewidth=2,
        label=f"BiLSTM (AUC = {temporal_auc:.4f})",
    )

    axis.plot(
        baseline_fpr,
        baseline_tpr,
        linewidth=2,
        label=f"Spatial Baseline (AUC = {baseline_auc:.4f})",
    )

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier",
    )

    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.set_title("Held-Out Video ROC Comparison")
    axis.grid(alpha=0.25)
    axis.legend()

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR / "test_roc_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_precision_recall_plot(
    labels,
    temporal_scores,
    baseline_scores,
):
    temporal_precision, temporal_recall, _ = (
        precision_recall_curve(
            labels,
            temporal_scores,
        )
    )

    baseline_precision, baseline_recall, _ = (
        precision_recall_curve(
            labels,
            baseline_scores,
        )
    )

    figure, axis = plt.subplots(
        figsize=(9, 7)
    )

    axis.plot(
        temporal_recall,
        temporal_precision,
        linewidth=2,
        label="EfficientNet-B0 + BiLSTM",
    )

    axis.plot(
        baseline_recall,
        baseline_precision,
        linewidth=2,
        label="Spatial Mean Baseline",
    )

    axis.axhline(
        float(labels.mean()),
        linestyle="--",
        label="Positive Class Prevalence",
    )

    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Video Precision-Recall Comparison")
    axis.grid(alpha=0.25)
    axis.legend()

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR / "test_precision_recall_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_comparison_plot(
    temporal_metrics,
    baseline_metrics,
    ablation_metrics,
):
    metric_names = (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
    )

    positions = np.arange(
        len(metric_names)
    )

    width = 0.25

    figure, axis = plt.subplots(
        figsize=(13, 7)
    )

    axis.bar(
        positions - width,
        [
            temporal_metrics[name]
            for name in metric_names
        ],
        width,
        label="Ordered BiLSTM",
    )

    axis.bar(
        positions,
        [
            baseline_metrics[name]
            for name in metric_names
        ],
        width,
        label="Spatial Baseline",
    )

    axis.bar(
        positions + width,
        [
            ablation_metrics[name]["mean"]
            for name in metric_names
        ],
        width,
        label="Shuffled BiLSTM",
    )

    axis.set_xticks(positions)

    axis.set_xticklabels(
        [
            name.replace("_", " ").title()
            for name in metric_names
        ],
        rotation=20,
        ha="right",
    )

    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Metric Score")
    axis.set_title("Video Model Comparative Evaluation")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR / "test_model_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_predictions(
    records,
    labels,
    temporal_scores,
    baseline_scores,
    temporal_predictions,
    baseline_predictions,
):
    path = REPORT_DIR / "test_predictions.csv"

    fields = [
        "video_path",
        "category",
        "group_id",
        "actual_label",
        "bilstm_score",
        "bilstm_prediction",
        "baseline_score",
        "baseline_prediction",
        "bilstm_correct",
        "baseline_correct",
    ]

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for index, record in enumerate(records):
            writer.writerow(
                {
                    "video_path": record["video_path"],
                    "category": record["category"],
                    "group_id": record["group_id"],
                    "actual_label": int(labels[index]),
                    "bilstm_score": float(temporal_scores[index]),
                    "bilstm_prediction": int(temporal_predictions[index]),
                    "baseline_score": float(baseline_scores[index]),
                    "baseline_prediction": int(baseline_predictions[index]),
                    "bilstm_correct": int(
                        temporal_predictions[index] == labels[index]
                    ),
                    "baseline_correct": int(
                        baseline_predictions[index] == labels[index]
                    ),
                }
            )


def perform_temporal_ablation(
    model,
    loader,
    device,
    expected_labels,
    threshold,
):
    runs = []

    for repeat in range(ABLATION_REPEATS):
        seed = SEED + repeat

        labels, scores, _ = collect_predictions(
            model,
            loader,
            device,
            shuffle=True,
            seed=seed,
        )

        if not np.array_equal(
            labels,
            expected_labels,
        ):
            raise RuntimeError(
                "Ablation sample ordering mismatch."
            )

        metrics = calculate_metrics(
            labels,
            scores,
            threshold=threshold,
        )

        runs.append(
            {
                "seed": seed,
                "metrics": metrics,
            }
        )

        print(
            f"Ablation Run {repeat + 1} "
            f"| Accuracy: {metrics['accuracy']:.4f} "
            f"| Balanced Accuracy: "
            f"{metrics['balanced_accuracy']:.4f} "
            f"| ROC-AUC: {metrics['roc_auc']:.4f}"
        )

    summary = {}

    for metric in (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
    ):
        values = [
            run["metrics"][metric]
            for run in runs
        ]

        summary[metric] = {
            "mean": float(np.mean(values)),
            "standard_deviation": float(
                np.std(values)
            ),
        }

    return {
        "repeats": ABLATION_REPEATS,
        "threshold": threshold,
        "runs": runs,
        "summary": summary,
    }


def print_comparison(
    temporal_metrics,
    baseline_metrics,
    ablation_summary,
):
    print("=" * 88)
    print("Held-Out Video Model Comparison")
    print("=" * 88)

    print(
        f"{'Metric':<24}"
        f"{'Ordered BiLSTM':>20}"
        f"{'Spatial Baseline':>22}"
        f"{'Shuffled BiLSTM':>22}"
    )

    print("-" * 88)

    for metric in (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
    ):
        name = metric.replace(
            "_",
            " ",
        ).title()

        print(
            f"{name:<24}"
            f"{temporal_metrics[metric] * 100:>19.2f}%"
            f"{baseline_metrics[metric] * 100:>21.2f}%"
            f"{ablation_summary[metric]['mean'] * 100:>21.2f}%"
        )

    print("-" * 88)


def save_classification_report(
    labels,
    predictions,
    filename,
):
    report = classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=["Real", "Fake"],
        zero_division=0,
        digits=4,
        output_dict=False,
    )

    if not isinstance(report, str):
        raise TypeError(
            "Expected a text classification report."
        )

    with (
        REPORT_DIR / filename
    ).open(
        "w",
        encoding="utf-8",
    ) as file:
        file.write(report)

    return report


def main():
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = get_device()

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    checkpoint_hash = get_file_hash(
        BEST_MODEL_PATH
    )

    encoder_hash = get_file_hash(
        IMAGE_MODEL_PATH
    )

    if checkpoint["encoder_checkpoint_sha256"] != encoder_hash:
        raise RuntimeError(
            "Spatial encoder checkpoint mismatch."
        )

    if checkpoint["sequence_length"] != SEQUENCE_LENGTH:
        raise RuntimeError(
            "Sequence length mismatch."
        )

    if checkpoint["feature_dim"] != FEATURE_DIM:
        raise RuntimeError(
            "Feature dimension mismatch."
        )

    temporal_threshold, baseline_threshold = (
        load_threshold_configuration(
            checkpoint,
            checkpoint_hash,
            encoder_hash,
        )
    )

    dataset = DeepfakeVideoDataset("test")

    if dataset.encoder_checkpoint_hash != encoder_hash:
        raise RuntimeError(
            "Test feature checkpoint mismatch."
        )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    model = create_model()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    print("DeepTrace AI - Video Model Evaluation")
    print("=" * 88)

    print("Architecture: EfficientNet-B0 + BiLSTM")
    print(f"Device: {device}")
    print(f"Checkpoint Epoch: {checkpoint['epoch']}")
    print(f"Test Videos: {len(dataset)}")
    print(f"Class Distribution: {dataset.get_class_counts()}")
    print(f"BiLSTM Threshold: {temporal_threshold:.6f}")
    print(f"Spatial Baseline Threshold: {baseline_threshold:.6f}")

    print("=" * 88)

    labels, temporal_scores, forward_time = (
        collect_predictions(
            model,
            loader,
            device,
        )
    )

    baseline_labels, baseline_scores = (
        collect_spatial_baseline(
            dataset
        )
    )

    if not np.array_equal(
        labels,
        baseline_labels,
    ):
        raise RuntimeError(
            "Classifier sample ordering mismatch."
        )

    temporal_result = evaluate_classifier(
        labels,
        temporal_scores,
        temporal_threshold,
    )

    baseline_result = evaluate_classifier(
        labels,
        baseline_scores,
        baseline_threshold,
    )

    print("=" * 88)
    print("Temporal-Order Ablation")
    print("=" * 88)

    ablation = perform_temporal_ablation(
        model,
        loader,
        device,
        labels,
        temporal_threshold,
    )

    temporal_metrics = temporal_result["metrics"]
    baseline_metrics = baseline_result["metrics"]

    temporal_predictions = temporal_result["predictions"]
    baseline_predictions = baseline_result["predictions"]

    print_comparison(
        temporal_metrics,
        baseline_metrics,
        ablation["summary"],
    )

    temporal_categories = evaluate_categories(
        dataset.records,
        labels,
        temporal_predictions,
    )

    baseline_categories = evaluate_categories(
        dataset.records,
        labels,
        baseline_predictions,
    )

    save_confusion_matrix(
        labels,
        temporal_predictions,
        "BiLSTM Video Confusion Matrix",
        "test_bilstm_confusion_matrix.png",
    )

    save_confusion_matrix(
        labels,
        baseline_predictions,
        "Spatial Baseline Confusion Matrix",
        "test_baseline_confusion_matrix.png",
    )

    save_roc_plot(
        labels,
        temporal_scores,
        baseline_scores,
        temporal_metrics["roc_auc"],
        baseline_metrics["roc_auc"],
    )

    save_precision_recall_plot(
        labels,
        temporal_scores,
        baseline_scores,
    )

    save_comparison_plot(
        temporal_metrics,
        baseline_metrics,
        ablation["summary"],
    )

    save_predictions(
        dataset.records,
        labels,
        temporal_scores,
        baseline_scores,
        temporal_predictions,
        baseline_predictions,
    )

    temporal_report = save_classification_report(
        labels,
        temporal_predictions,
        "test_bilstm_classification_report.txt",
    )

    baseline_report = save_classification_report(
        labels,
        baseline_predictions,
        "test_baseline_classification_report.txt",
    )

    print("=" * 88)
    print("BiLSTM Classification Report")
    print("=" * 88)

    print(temporal_report)

    print("=" * 88)
    print("Spatial Baseline Classification Report")
    print("=" * 88)

    print(baseline_report)

    print("=" * 88)
    print("BiLSTM Confusion Matrix")
    print("=" * 88)

    print(f"True Negatives: {temporal_metrics['true_negatives']}")
    print(f"False Positives: {temporal_metrics['false_positives']}")
    print(f"False Negatives: {temporal_metrics['false_negatives']}")
    print(f"True Positives: {temporal_metrics['true_positives']}")

    print("=" * 88)
    print("Manipulation Category Comparison")
    print("=" * 88)

    print(
        f"{'Category':<24}"
        f"{'BiLSTM':>20}"
        f"{'Spatial Baseline':>24}"
    )

    for category in temporal_categories:
        temporal = temporal_categories[category]
        baseline = baseline_categories[category]

        temporal_text = (
            f"{temporal['correct_predictions']}/"
            f"{temporal['total_videos']} "
            f"({temporal['recognition_rate'] * 100:.2f}%)"
        )

        baseline_text = (
            f"{baseline['correct_predictions']}/"
            f"{baseline['total_videos']} "
            f"({baseline['recognition_rate'] * 100:.2f}%)"
        )

        print(
            f"{category:<24}"
            f"{temporal_text:>20}"
            f"{baseline_text:>24}"
        )

    average_forward_ms = (
        forward_time / len(dataset) * 1000
    )

    auc_difference = (
        temporal_metrics["roc_auc"]
        - ablation["summary"]["roc_auc"]["mean"]
    )

    balanced_accuracy_difference = (
        temporal_metrics["balanced_accuracy"]
        - ablation["summary"]["balanced_accuracy"]["mean"]
    )

    result = {
        "architecture": "EfficientNet-B0 + BiLSTM",
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": checkpoint_hash,
        "encoder_checkpoint_sha256": encoder_hash,
        "dataset_split": "test",
        "test_videos": len(dataset),
        "device": str(device),
        "temporal_classifier": {
            "threshold": temporal_threshold,
            "metrics": temporal_metrics,
            "category_performance": temporal_categories,
        },
        "spatial_baseline": {
            "threshold": baseline_threshold,
            "metrics": baseline_metrics,
            "category_performance": baseline_categories,
        },
        "temporal_ablation": ablation,
        "temporal_order_effect": {
            "roc_auc_difference": auc_difference,
            "balanced_accuracy_difference": balanced_accuracy_difference,
        },
        "inference": {
            "total_bilstm_forward_seconds": forward_time,
            "average_bilstm_forward_ms_per_video": average_forward_ms,
            "batch_size": BATCH_SIZE,
            "includes_spatial_encoding": False,
        },
    }

    with (
        REPORT_DIR / "test_results.json"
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

    print("=" * 88)
    print("Temporal Order Effect")
    print("=" * 88)

    print(
        f"Ordered ROC-AUC: "
        f"{temporal_metrics['roc_auc']:.4f}"
    )

    print(
        f"Shuffled Mean ROC-AUC: "
        f"{ablation['summary']['roc_auc']['mean']:.4f}"
    )

    print(
        f"Shuffled ROC-AUC Standard Deviation: "
        f"{ablation['summary']['roc_auc']['standard_deviation']:.4f}"
    )

    print(f"ROC-AUC Difference: {auc_difference:.4f}")

    print(
        f"Balanced Accuracy Difference: "
        f"{balanced_accuracy_difference:.4f}"
    )

    print("=" * 88)
    print("Inference Performance")
    print("=" * 88)

    print(
        f"Total BiLSTM Forward Time: "
        f"{forward_time:.6f}s"
    )

    print(
        f"Average Batched Forward Time Per Video: "
        f"{average_forward_ms:.4f}ms"
    )

    print("Spatial Encoding Included: No")

    print("=" * 88)
    print(f"Evaluation Reports: {REPORT_DIR}")
    print("Video Model Evaluation: COMPLETED")


if __name__ == "__main__":
    main()