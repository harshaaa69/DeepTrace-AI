import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.image.config import (
    VAL_MANIFEST,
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


def collect_predictions(model, loader, device):
    labels_list = []
    probabilities_list = []

    model.eval()

    with torch.inference_mode():
        for images, labels in tqdm(
            loader,
            desc="Validation Inference",
        ):
            images = images.to(device)

            probabilities = torch.sigmoid(
                model(images)
            )

            labels_list.extend(
                labels.cpu().tolist()
            )

            probabilities_list.extend(
                probabilities.cpu().tolist()
            )

    return (
        np.asarray(
            labels_list,
            dtype=np.int64,
        ),
        np.asarray(
            probabilities_list,
            dtype=np.float64,
        ),
    )


def find_optimal_threshold(labels, probabilities):
    fpr, tpr, thresholds = roc_curve(
        labels,
        probabilities,
        drop_intermediate=False,
    )

    valid_indices = np.flatnonzero(
        np.isfinite(thresholds)
        & (thresholds >= 0)
        & (thresholds <= 1)
    )

    if valid_indices.size == 0:
        raise RuntimeError(
            "No valid classification thresholds found."
        )

    scores = tpr - fpr

    best_index = valid_indices[
        np.argmax(scores[valid_indices])
    ]

    return (
        float(thresholds[best_index]),
        float(scores[best_index]),
    )


def save_threshold_plot(labels, probabilities, best_threshold):
    thresholds = np.linspace(
        0.01,
        0.99,
        99,
    )

    balanced_accuracy = []
    sensitivity = []
    specificity = []

    for threshold in thresholds:
        metrics = calculate_metrics(
            labels,
            probabilities,
            threshold=float(threshold),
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

    plt.figure(figsize=(10, 6))

    plt.plot(
        thresholds,
        balanced_accuracy,
        label="Balanced Accuracy",
    )

    plt.plot(
        thresholds,
        sensitivity,
        label="Sensitivity",
    )

    plt.plot(
        thresholds,
        specificity,
        label="Specificity",
    )

    plt.axvline(
        best_threshold,
        linestyle="--",
        label=f"Selected Threshold: {best_threshold:.4f}",
    )

    plt.xlabel("Classification Threshold")
    plt.ylabel("Metric Score")
    plt.title("Validation Threshold Optimization")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "threshold_optimization.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close()


def print_comparison(default_metrics, optimized_metrics):
    print("-" * 72)

    print(
        f"{'Metric':<24}"
        f"{'Default':>20}"
        f"{'Optimized':>20}"
    )

    print("-" * 72)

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
        print(
            f"{metric.replace('_', ' ').title():<24}"
            f"{default_metrics[metric]:>20.4f}"
            f"{optimized_metrics[metric]:>20.4f}"
        )

    print("-" * 72)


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

    model = create_model(
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    dataset = DeepfakeImageDataset(
        VAL_MANIFEST,
        get_eval_transforms(),
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    print("DeepTrace AI - Threshold Optimization")
    print("=" * 72)
    print(f"Device: {device}")
    print(f"Checkpoint Epoch: {checkpoint['epoch']}")
    print(f"Validation Images: {len(dataset)}")
    print("Optimization Method: Youden's J Statistic")
    print("=" * 72)

    labels, probabilities = collect_predictions(
        model,
        loader,
        device,
    )

    optimal_threshold, youden_score = (
        find_optimal_threshold(
            labels,
            probabilities,
        )
    )

    default_metrics = calculate_metrics(
        labels,
        probabilities,
        threshold=0.5,
    )

    optimized_metrics = calculate_metrics(
        labels,
        probabilities,
        threshold=optimal_threshold,
    )

    print("=" * 72)
    print("Threshold Optimization Results")
    print("=" * 72)

    print("Default Threshold: 0.500000")
    print(f"Optimal Threshold: {optimal_threshold:.6f}")
    print(f"Youden's J Statistic: {youden_score:.6f}")

    print_comparison(
        default_metrics,
        optimized_metrics,
    )

    result = {
        "architecture": "EfficientNet-B0",
        "checkpoint_epoch": checkpoint["epoch"],
        "dataset_split": "validation",
        "optimization_method": "Youden J Statistic",
        "default_threshold": 0.5,
        "optimal_threshold": optimal_threshold,
        "youden_j": youden_score,
        "default_metrics": default_metrics,
        "optimized_metrics": optimized_metrics,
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
        labels,
        probabilities,
        optimal_threshold,
    )

    print(f"Threshold Configuration: {output_path}")
    print("Threshold Optimization: COMPLETED")


if __name__ == "__main__":
    main()