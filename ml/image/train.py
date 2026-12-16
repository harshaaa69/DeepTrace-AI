import argparse
import csv
import math
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.image.config import (
    TRAIN_MANIFEST,
    VAL_MANIFEST,
    MODEL_DIR,
    REPORT_DIR,
    BEST_MODEL_PATH,
    BATCH_SIZE,
    NUM_WORKERS,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    EARLY_STOPPING_PATIENCE,
    SEED,
)

from ml.image.dataset import DeepfakeImageDataset
from ml.image.model import create_model

from ml.image.transforms import (
    get_train_transforms,
    get_eval_transforms,
)

from ml.utils.device import get_device
from ml.utils.metrics import calculate_metrics
from ml.utils.seed import set_seed


def create_loaders(batch_size):
    train_dataset = DeepfakeImageDataset(
        TRAIN_MANIFEST,
        get_train_transforms(),
    )

    val_dataset = DeepfakeImageDataset(
        VAL_MANIFEST,
        get_eval_transforms(),
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    return train_dataset, val_dataset, train_loader, val_loader


def run_epoch(
    model,
    loader,
    criterion,
    device,
    epoch,
    total_epochs,
    optimizer=None,
):
    training = optimizer is not None

    if training:
        model.train()
        stage = "TRAIN"
    else:
        model.eval()
        stage = "VAL"

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_probabilities = []

    progress = tqdm(
        loader,
        desc=f"Epoch {epoch}/{total_epochs} {stage}",
        leave=False,
    )

    with torch.set_grad_enabled(training):
        for images, labels in progress:
            images = images.to(device)
            labels = labels.to(device)

            if optimizer is not None:
                optimizer.zero_grad(
                    set_to_none=True
                )

            logits = model(images)
            loss = criterion(logits, labels)

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    "Non-finite loss detected."
                )

            if optimizer is not None:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)

            total_loss += (
                loss.item() * batch_size
            )

            total_samples += batch_size

            probabilities = torch.sigmoid(
                logits.detach()
            )

            all_labels.extend(
                labels.detach().cpu().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().tolist()
            )

            progress.set_postfix(
                loss=f"{total_loss / total_samples:.4f}"
            )

    if total_samples == 0:
        raise RuntimeError("Empty DataLoader.")

    metrics = calculate_metrics(
        all_labels,
        all_probabilities,
    )

    metrics["loss"] = (
        total_loss / total_samples
    )

    return metrics


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    metrics,
    positive_weight,
):
    checkpoint = {
        "architecture": "EfficientNet-B0",
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "validation_metrics": metrics,
        "positive_weight": positive_weight,
        "threshold": 0.5,
        "image_size": 224,
        "class_names": {
            0: "Real",
            1: "Fake",
        },
    }

    torch.save(
        checkpoint,
        BEST_MODEL_PATH,
    )


def save_history(history):
    history_path = (
        REPORT_DIR / "training_history.csv"
    )

    if not history:
        return

    with history_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys()),
        )

        writer.writeheader()
        writer.writerows(history)


def save_training_plots(history):
    epochs = [
        record["epoch"]
        for record in history
    ]

    plot_configurations = [
        (
            "loss",
            "Training and Validation Loss",
            "Loss",
        ),
        (
            "accuracy",
            "Training and Validation Accuracy",
            "Accuracy",
        ),
        (
            "balanced_accuracy",
            "Training and Validation Balanced Accuracy",
            "Balanced Accuracy",
        ),
        (
            "f1",
            "Training and Validation F1-Score",
            "F1-Score",
        ),
        (
            "roc_auc",
            "Training and Validation ROC-AUC",
            "ROC-AUC",
        ),
    ]

    for metric, title, ylabel in plot_configurations:
        train_values = [
            record[f"train_{metric}"]
            for record in history
        ]

        val_values = [
            record[f"val_{metric}"]
            for record in history
        ]

        plt.figure(figsize=(9, 5))

        plt.plot(
            epochs,
            train_values,
            marker="o",
            label="Training",
        )

        plt.plot(
            epochs,
            val_values,
            marker="s",
            label="Validation",
        )

        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.xticks(epochs)
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            REPORT_DIR / f"{metric}.png",
            dpi=180,
            bbox_inches="tight",
        )

        plt.close()


def print_epoch_results(
    epoch,
    total_epochs,
    train_metrics,
    val_metrics,
    learning_rate,
    elapsed,
):
    print("=" * 72)

    print(
        f"Epoch {epoch}/{total_epochs} "
        f"| Duration: {elapsed:.2f}s "
        f"| LR: {learning_rate:.8f}"
    )

    print("-" * 72)

    print(
        f"{'Metric':<24}"
        f"{'Training':>20}"
        f"{'Validation':>20}"
    )

    print("-" * 72)

    metric_names = [
        "loss",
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
            f"{train_metrics[metric]:>20.4f}"
            f"{val_metrics[metric]:>20.4f}"
        )

    print("-" * 72)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError(
            "Epochs and batch size must be positive."
        )

    set_seed(SEED)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = get_device()

    print("DeepTrace AI - Image Model Training")
    print("=" * 72)

    (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
    ) = create_loaders(args.batch_size)

    positive_weight = (
        train_dataset.get_positive_weight()
    )

    model = create_model(
        pretrained=True
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [positive_weight],
            dtype=torch.float32,
            device=device,
        )
    )

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=0.000001,
    )

    print("Architecture: EfficientNet-B0")
    print("Pretrained Weights: ImageNet")
    print(f"Device: {device}")
    print(f"Training Images: {len(train_dataset)}")
    print(f"Validation Images: {len(val_dataset)}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Maximum Epochs: {args.epochs}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Positive Class Weight: {positive_weight}")
    print("Optimizer: AdamW")
    print("Loss Function: BCEWithLogitsLoss")
    print("Checkpoint Metric: Validation ROC-AUC")
    print("=" * 72)

    best_auc = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    training_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()

        current_lr = optimizer.param_groups[0]["lr"]

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
            total_epochs=args.epochs,
            optimizer=optimizer,
        )

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
            total_epochs=args.epochs,
        )

        val_auc = val_metrics["roc_auc"]

        if not math.isfinite(val_auc):
            raise RuntimeError(
                "Validation ROC-AUC is not finite."
            )

        scheduler.step(val_auc)

        elapsed = (
            time.perf_counter() - epoch_start
        )

        print_epoch_results(
            epoch=epoch,
            total_epochs=args.epochs,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            learning_rate=current_lr,
            elapsed=elapsed,
        )

        record = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "duration_seconds": elapsed,
        }

        record.update(
            {
                f"train_{key}": value
                for key, value in train_metrics.items()
            }
        )

        record.update(
            {
                f"val_{key}": value
                for key, value in val_metrics.items()
            }
        )

        history.append(record)

        if val_auc > best_auc:
            best_auc = val_auc
            best_epoch = epoch
            epochs_without_improvement = 0

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=val_metrics,
                positive_weight=positive_weight,
            )

            print(
                f"Best Model Saved | "
                f"Validation ROC-AUC: {best_auc:.4f}"
            )

        else:
            epochs_without_improvement += 1

            print(
                "No Improvement: "
                f"{epochs_without_improvement}/"
                f"{EARLY_STOPPING_PATIENCE}"
            )

        save_history(history)
        save_training_plots(history)

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):
            print("Early Stopping Triggered")
            break

    total_duration = (
        time.perf_counter() - training_start
    )

    print("=" * 72)
    print("DeepTrace AI - Training Summary")
    print("=" * 72)

    print(f"Completed Epochs: {len(history)}")
    print(f"Best Epoch: {best_epoch}")
    print(f"Best Validation ROC-AUC: {best_auc:.4f}")
    print(
        f"Total Training Duration: "
        f"{total_duration / 60:.2f} minutes"
    )

    print(
        f"Best Model: {BEST_MODEL_PATH.name}"
    )

    print(f"Training Reports: {REPORT_DIR}")
    print("Image Model Training: COMPLETED")


if __name__ == "__main__":
    main()