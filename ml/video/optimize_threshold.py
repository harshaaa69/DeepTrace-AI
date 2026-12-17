import hashlib
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.video.config import (
    ROOT,
    IMAGE_MODEL_PATH,
    BEST_MODEL_PATH,
    REPORT_DIR,
    BATCH_SIZE,
    NUM_WORKERS,
)

from ml.video.dataset import DeepfakeVideoDataset
from ml.video.model import create_model

from ml.utils.device import get_device
from ml.utils.metrics import calculate_metrics


def get_file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def collect_predictions(model, loader, device):
    labels_list = []
    scores_list = []

    model.eval()

    with torch.inference_mode():
        for features, labels in tqdm(
            loader,
            desc="BiLSTM Validation Inference",
        ):
            features = features.to(device)

            scores = torch.sigmoid(
                model(features)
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

    if not np.isfinite(scores).all():
        raise RuntimeError(
            "Non-finite BiLSTM prediction scores."
        )

    return labels, scores


def collect_baseline_predictions(dataset):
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

            if not np.isfinite(frame_scores).all():
                raise RuntimeError(
                    "Invalid frame scores."
                )

            scores.append(
                float(
                    np.mean(frame_scores)
                )
            )

        labels.append(
            int(record["label"])
        )

    return (
        np.asarray(labels, dtype=np.int64),
        np.asarray(scores, dtype=np.float64),
    )


def find_optimal_threshold(labels, scores):
    fpr, tpr, thresholds = roc_curve(
        labels,
        scores,
        drop_intermediate=False,
    )

    valid_indices = np.flatnonzero(
        np.isfinite(thresholds)
        & (thresholds >= 0)
        & (thresholds <= 1)
    )

    if valid_indices.size == 0:
        raise RuntimeError(
            "No valid thresholds found."
        )

    youden_scores = tpr - fpr

    best_index = valid_indices[
        np.argmax(
            youden_scores[valid_indices]
        )
    ]

    return (
        float(thresholds[best_index]),
        float(youden_scores[best_index]),
    )


def optimize_classifier(labels, scores):
    threshold, youden_j = (
        find_optimal_threshold(
            labels,
            scores,
        )
    )

    return {
        "default_threshold": 0.5,
        "optimal_threshold": threshold,
        "youden_j": youden_j,
        "default_metrics": calculate_metrics(
            labels,
            scores,
            threshold=0.5,
        ),
        "optimized_metrics": calculate_metrics(
            labels,
            scores,
            threshold=threshold,
        ),
    }


def print_results(name, result):
    print("=" * 72)
    print(name)
    print("=" * 72)

    print("Default Threshold: 0.500000")

    print(
        f"Optimal Threshold: "
        f"{result['optimal_threshold']:.6f}"
    )

    print(
        f"Youden's J Statistic: "
        f"{result['youden_j']:.6f}"
    )

    print("-" * 72)

    print(
        f"{'Metric':<24}"
        f"{'Default':>20}"
        f"{'Optimized':>20}"
    )

    print("-" * 72)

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
            f"{result['default_metrics'][metric]:>20.4f}"
            f"{result['optimized_metrics'][metric]:>20.4f}"
        )

    print("-" * 72)


def save_threshold_plot(
    labels,
    scores,
    threshold,
    title,
    filename,
):
    thresholds = np.linspace(
        0.0,
        1.0,
        201,
    )

    balanced_accuracy = []
    sensitivity = []
    specificity = []

    for value in thresholds:
        metrics = calculate_metrics(
            labels,
            scores,
            threshold=float(value),
        )

        balanced_accuracy.append(
            metrics["balanced_accuracy"]
        )

        sensitivity.append(
            metrics["recall"]
        )

        specificity.append(
            metrics["specificity"]
        )

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    axis.plot(
        thresholds,
        balanced_accuracy,
        label="Balanced Accuracy",
    )

    axis.plot(
        thresholds,
        sensitivity,
        label="Sensitivity",
    )

    axis.plot(
        thresholds,
        specificity,
        label="Specificity",
    )

    axis.axvline(
        threshold,
        linestyle="--",
        label=f"Threshold: {threshold:.4f}",
    )

    axis.set_title(title)
    axis.set_xlabel(
        "Classification Threshold"
    )
    axis.set_ylabel("Metric Score")
    axis.set_ylim(0, 1.05)
    axis.grid(alpha=0.25)
    axis.legend()

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR / filename,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_comparison_plot(
    temporal_result,
    baseline_result,
):
    metrics = (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
    )

    labels = [
        metric.replace("_", " ").title()
        for metric in metrics
    ]

    temporal_values = [
        temporal_result["optimized_metrics"][metric]
        for metric in metrics
    ]

    baseline_values = [
        baseline_result["optimized_metrics"][metric]
        for metric in metrics
    ]

    positions = np.arange(
        len(metrics)
    )

    width = 0.35

    figure, axis = plt.subplots(
        figsize=(12, 6)
    )

    axis.bar(
        positions - width / 2,
        temporal_values,
        width,
        label="EfficientNet-B0 + BiLSTM",
    )

    axis.bar(
        positions + width / 2,
        baseline_values,
        width,
        label="Spatial Mean Baseline",
    )

    axis.set_xticks(positions)
    axis.set_xticklabels(
        labels,
        rotation=20,
        ha="right",
    )

    axis.set_ylabel("Metric Score")
    axis.set_ylim(0, 1.05)

    axis.set_title(
        "Validation Classifier Comparison"
    )

    axis.legend()
    axis.grid(
        axis="y",
        alpha=0.25,
    )

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR / "validation_model_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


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

    encoder_hash = get_file_hash(
        IMAGE_MODEL_PATH
    )

    video_checkpoint_hash = get_file_hash(
        BEST_MODEL_PATH
    )

    if (
        checkpoint["encoder_checkpoint_sha256"]
        != encoder_hash
    ):
        raise RuntimeError(
            "Spatial encoder checkpoint mismatch."
        )

    dataset = DeepfakeVideoDataset(
        "val"
    )

    if (
        dataset.encoder_checkpoint_hash
        != encoder_hash
    ):
        raise RuntimeError(
            "Validation feature checkpoint mismatch."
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

    print(
        "DeepTrace AI - Video Threshold Optimization"
    )

    print("=" * 72)
    print("Architecture: EfficientNet-B0 + BiLSTM")
    print(f"Device: {device}")
    print(f"Checkpoint Epoch: {checkpoint['epoch']}")
    print(f"Validation Videos: {len(dataset)}")
    print("Method: Youden's J Statistic")
    print("=" * 72)

    temporal_labels, temporal_scores = (
        collect_predictions(
            model,
            loader,
            device,
        )
    )

    baseline_labels, baseline_scores = (
        collect_baseline_predictions(
            dataset
        )
    )

    if not np.array_equal(
        temporal_labels,
        baseline_labels,
    ):
        raise RuntimeError(
            "Classifier sample ordering mismatch."
        )

    temporal_result = optimize_classifier(
        temporal_labels,
        temporal_scores,
    )

    baseline_result = optimize_classifier(
        baseline_labels,
        baseline_scores,
    )

    print_results(
        "EfficientNet-B0 + BiLSTM",
        temporal_result,
    )

    print_results(
        "EfficientNet-B0 Spatial Mean Baseline",
        baseline_result,
    )

    result = {
        "architecture": "EfficientNet-B0 + BiLSTM",
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": video_checkpoint_hash,
        "encoder_checkpoint_sha256": encoder_hash,
        "dataset_split": "validation",
        "validation_videos": len(dataset),
        "optimization_method": "Youden J Statistic",
        "temporal_classifier": temporal_result,
        "spatial_baseline": baseline_result,
    }

    output_path = (
        REPORT_DIR / "threshold_config.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            indent=4,
            allow_nan=False,
        )

    save_threshold_plot(
        temporal_labels,
        temporal_scores,
        temporal_result["optimal_threshold"],
        "BiLSTM Threshold Optimization",
        "threshold_optimization.png",
    )

    save_threshold_plot(
        baseline_labels,
        baseline_scores,
        baseline_result["optimal_threshold"],
        "Spatial Baseline Threshold Optimization",
        "baseline_threshold_optimization.png",
    )

    save_comparison_plot(
        temporal_result,
        baseline_result,
    )

    print("=" * 72)

    print(
        f"Threshold Configuration: {output_path}"
    )

    print(
        "Video Threshold Optimization: COMPLETED"
    )


if __name__ == "__main__":
    main()