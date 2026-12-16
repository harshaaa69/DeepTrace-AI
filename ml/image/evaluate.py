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

from ml.image.config import (
    TEST_MANIFEST,
    BEST_MODEL_PATH,
    REPORT_DIR,
    BATCH_SIZE,
    NUM_WORKERS,
)

from ml.image.dataset import DeepfakeImageDataset
from ml.image.model import create_model
from ml.image.transforms import get_eval_transforms
from ml.utils.device import get_device
from ml.utils.metrics import calculate_metrics


def load_threshold(checkpoint):
    path = REPORT_DIR / "threshold_config.json"

    if not path.is_file():
        raise FileNotFoundError(
            f"Threshold configuration not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        configuration = json.load(file)

    if configuration["checkpoint_epoch"] != checkpoint["epoch"]:
        raise RuntimeError(
            "Threshold and checkpoint epochs do not match."
        )

    if configuration["dataset_split"] != "validation":
        raise RuntimeError(
            "Threshold must be selected using validation data."
        )

    threshold = float(
        configuration["optimal_threshold"]
    )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Invalid classification threshold."
        )

    return threshold


def synchronize_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize()

    elif device.type == "mps":
        torch.mps.synchronize()


def collect_predictions(model, loader, device):
    labels_list = []
    scores_list = []

    total_inference_time = 0.0

    model.eval()

    with torch.inference_mode():
        for images, labels in tqdm(
            loader,
            desc="Test Dataset Inference",
        ):
            images = images.to(device)

            synchronize_device(device)

            start_time = time.perf_counter()

            logits = model(images)
            scores = torch.sigmoid(logits)

            synchronize_device(device)

            total_inference_time += (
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
            "Test dataset is empty."
        )

    if not np.isfinite(scores).all():
        raise RuntimeError(
            "Non-finite prediction scores detected."
        )

    return labels, scores, total_inference_time


def save_confusion_matrix(labels, predictions):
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

    axis.set_title(
        "EfficientNet-B0 Test Confusion Matrix"
    )

    figure.tight_layout()

    figure.savefig(
        REPORT_DIR / "test_confusion_matrix.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_roc_curve(labels, scores, auc):
    fpr, tpr, _ = roc_curve(
        labels,
        scores,
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"EfficientNet-B0 (AUC = {auc:.4f})",
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier",
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Test Dataset ROC Curve")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "test_roc_curve.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()


def save_precision_recall_curve(labels, scores):
    precision, recall, _ = precision_recall_curve(
        labels,
        scores,
    )

    average_precision = float(
        average_precision_score(
            labels,
            scores,
        )
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        recall,
        precision,
        linewidth=2,
        label=f"Average Precision = {average_precision:.4f}",
    )

    plt.axhline(
        float(labels.mean()),
        linestyle="--",
        label="Positive Class Prevalence",
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Test Precision-Recall Curve")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "test_precision_recall_curve.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    return average_precision


def save_predictions(
    records,
    labels,
    scores,
    predictions,
):
    output_path = (
        REPORT_DIR / "test_predictions.csv"
    )

    fields = [
        "path",
        "category",
        "video_path",
        "group_id",
        "actual_label",
        "predicted_label",
        "fake_score",
        "correct",
    ]

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for record, label, score, prediction in zip(
            records,
            labels,
            scores,
            predictions,
            strict=True,
        ):
            writer.writerow(
                {
                    "path": record["path"],
                    "category": record["category"],
                    "video_path": record["video_path"],
                    "group_id": record["group_id"],
                    "actual_label": int(label),
                    "predicted_label": int(prediction),
                    "fake_score": float(score),
                    "correct": int(label == prediction),
                }
            )


def evaluate_categories(records, labels, predictions):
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
            "total_images": total,
            "correct_predictions": correct,
            "incorrect_predictions": total - correct,
            "recognition_rate": correct / total,
        }

    return results


def print_metrics(metrics):
    print("=" * 72)
    print("Held-Out Test Performance")
    print("=" * 72)

    metric_names = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
    ]

    for metric in metric_names:
        name = metric.replace("_", " ").title()

        print(
            f"{name:<30}: "
            f"{metrics[metric] * 100:.2f}%"
        )

    print("-" * 72)

    print(
        f"True Negatives:  "
        f"{metrics['true_negatives']}"
    )

    print(
        f"False Positives: "
        f"{metrics['false_positives']}"
    )

    print(
        f"False Negatives: "
        f"{metrics['false_negatives']}"
    )

    print(
        f"True Positives:  "
        f"{metrics['true_positives']}"
    )


def main():
    if not BEST_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {BEST_MODEL_PATH}"
        )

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

    threshold = load_threshold(checkpoint)

    model = create_model(
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    dataset = DeepfakeImageDataset(
        TEST_MANIFEST,
        get_eval_transforms(),
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    print("DeepTrace AI - Image Model Evaluation")
    print("=" * 72)

    print("Architecture: EfficientNet-B0")
    print(f"Device: {device}")
    print(f"Checkpoint Epoch: {checkpoint['epoch']}")
    print(f"Classification Threshold: {threshold:.6f}")
    print(f"Test Images: {len(dataset)}")
    print(f"Test Class Distribution: {dataset.get_class_counts()}")

    print("=" * 72)

    labels, scores, inference_time = collect_predictions(
        model,
        loader,
        device,
    )

    predictions = (
        scores >= threshold
    ).astype(np.int64)

    metrics = calculate_metrics(
        labels,
        scores,
        threshold=threshold,
    )

    average_precision = save_precision_recall_curve(
        labels,
        scores,
    )

    report = classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=["Real", "Fake"],
        zero_division=0,
        output_dict=True,
    )

    report_text = classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=["Real", "Fake"],
        zero_division=0,
        digits=4,
    )

    category_results = evaluate_categories(
        dataset.records,
        labels,
        predictions,
    )

    save_confusion_matrix(
        labels,
        predictions,
    )

    save_roc_curve(
        labels,
        scores,
        metrics["roc_auc"],
    )

    save_predictions(
        dataset.records,
        labels,
        scores,
        predictions,
    )

    average_inference_ms = (
        inference_time / len(labels) * 1000
    )

    with BEST_MODEL_PATH.open("rb") as file:
        checkpoint_hash = hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()

    result = {
        "architecture": "EfficientNet-B0",
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": checkpoint_hash,
        "dataset_split": "test",
        "test_images": len(dataset),
        "threshold": threshold,
        "device": str(device),
        "metrics": metrics,
        "average_precision": average_precision,
        "classification_report": report,
        "category_performance": category_results,
        "inference": {
            "total_forward_seconds": inference_time,
            "average_forward_ms_per_image": average_inference_ms,
            "batch_size": BATCH_SIZE,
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

    with (
        REPORT_DIR / "test_classification_report.txt"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:
        if not isinstance(report_text, str):
            raise TypeError("Expected a text classification report.")

        file.write(report_text)

    print_metrics(metrics)

    print("=" * 72)
    print("Classification Report")
    print("=" * 72)

    print(report_text)

    print("=" * 72)
    print("Manipulation Category Performance")
    print("=" * 72)

    for category, values in category_results.items():
        print(
            f"{category:<20}: "
            f"{values['correct_predictions']}/"
            f"{values['total_images']} "
            f"({values['recognition_rate'] * 100:.2f}%)"
        )

    print("=" * 72)
    print("Inference Performance")
    print("=" * 72)

    print(f"Average Precision: {average_precision:.4f}")
    print(f"Total Forward Time: {inference_time:.4f}s")

    print(
        f"Average Batched Forward Time Per Image: "
        f"{average_inference_ms:.4f}ms"
    )

    print("=" * 72)

    print(f"Evaluation Reports: {REPORT_DIR}")
    print("Image Model Evaluation: COMPLETED")


if __name__ == "__main__":
    main()