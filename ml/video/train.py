import argparse
import csv
import hashlib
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

from ml.video.config import (
    IMAGE_MODEL_PATH,
    MODEL_DIR,
    REPORT_DIR,
    BEST_MODEL_PATH,
    SEQUENCE_LENGTH,
    FEATURE_DIM,
    HIDDEN_SIZE,
    NUM_LSTM_LAYERS,
    DROPOUT,
    BATCH_SIZE,
    NUM_WORKERS,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    EARLY_STOPPING_PATIENCE,
    SEED,
    CLASS_NAMES,
)

from ml.video.dataset import DeepfakeVideoDataset
from ml.video.model import create_model

from ml.utils.device import get_device
from ml.utils.metrics import calculate_metrics
from ml.utils.seed import set_seed


def create_loaders(batch_size):
    train_dataset = DeepfakeVideoDataset("train")
    val_dataset = DeepfakeVideoDataset("val")

    with IMAGE_MODEL_PATH.open("rb") as file:
        checkpoint_hash = hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()

    if (
        train_dataset.encoder_checkpoint_hash != checkpoint_hash
        or val_dataset.encoder_checkpoint_hash != checkpoint_hash
    ):
        raise RuntimeError(
            "Spatial encoder checkpoint mismatch."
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

    return (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
        checkpoint_hash,
    )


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

    model.train(training)

    stage = "TRAIN" if training else "VAL"

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_scores = []

    progress = tqdm(
        loader,
        desc=f"Epoch {epoch}/{total_epochs} {stage}",
        leave=False,
    )

    with torch.set_grad_enabled(training):
        for features, labels in progress:
            features = features.to(device)
            labels = labels.to(device)

            if optimizer is not None:
                optimizer.zero_grad(
                    set_to_none=True
                )

            logits = model(features)

            loss = criterion(
                logits,
                labels,
            )

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    "Non-finite training loss detected."
                )

            if optimizer is not None:
                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                    error_if_nonfinite=True,
                )

                optimizer.step()

            batch_size = labels.size(0)

            total_loss += (
                loss.item() * batch_size
            )

            total_samples += batch_size

            scores = torch.sigmoid(
                logits.detach()
            )

            all_labels.extend(
                labels.detach().cpu().tolist()
            )

            all_scores.extend(
                scores.cpu().tolist()
            )

            progress.set_postfix(
                loss=f"{total_loss / total_samples:.4f}"
            )

    if total_samples == 0:
        raise RuntimeError(
            "Empty video DataLoader."
        )

    metrics = calculate_metrics(
        all_labels,
        all_scores,
        threshold=0.5,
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
    checkpoint_hash,
    output_path,
):
    checkpoint = {
        "architecture": "EfficientNet-B0 + BiLSTM",
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "validation_metrics": metrics,
        "encoder_checkpoint_sha256": checkpoint_hash,
        "sequence_length": SEQUENCE_LENGTH,
        "feature_dim": FEATURE_DIM,
        "hidden_size": HIDDEN_SIZE,
        "num_lstm_layers": NUM_LSTM_LAYERS,
        "dropout": DROPOUT,
        "positive_weight": positive_weight,
        "threshold": 0.5,
        "class_names": CLASS_NAMES,
    }

    temporary_path = output_path.with_suffix(
        ".tmp"
    )

    torch.save(
        checkpoint,
        temporary_path,
    )

    temporary_path.replace(
        output_path
    )


def save_history(history, report_dir):
    if not history:
        return

    output_path = (
        report_dir / "training_history.csv"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(
                history[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(history)


def save_training_plots(history, report_dir):
    epochs = [
        record["epoch"]
        for record in history
    ]

    configurations = [
        ("loss", "Loss"),
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Balanced Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("specificity", "Specificity"),
        ("f1", "F1-Score"),
        ("roc_auc", "ROC-AUC"),
    ]

    for metric, label in configurations:
        train_values = [
            record[f"train_{metric}"]
            for record in history
        ]

        val_values = [
            record[f"val_{metric}"]
            for record in history
        ]

        figure, axis = plt.subplots(
            figsize=(9, 5)
        )

        axis.plot(
            epochs,
            train_values,
            marker="o",
            label="Training",
        )

        axis.plot(
            epochs,
            val_values,
            marker="s",
            label="Validation",
        )

        axis.set_title(
            f"Video Model - {label}"
        )

        axis.set_xlabel("Epoch")
        axis.set_ylabel(label)
        axis.set_xticks(epochs)
        axis.grid(alpha=0.25)
        axis.legend()

        figure.tight_layout()

        figure.savefig(
            report_dir / f"{metric}.png",
            dpi=180,
            bbox_inches="tight",
        )

        plt.close(figure)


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

    metric_names = (
        "loss",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
    )

    for metric in metric_names:
        name = metric.replace(
            "_",
            " ",
        ).title()

        print(
            f"{name:<24}"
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

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error(
            "Epoch count must be positive."
        )

    if args.batch_size < 1:
        parser.error(
            "Batch size must be positive."
        )

    total_epochs = (
        1 if args.smoke else args.epochs
    )

    model_path = (
        MODEL_DIR / "bilstm_smoke.pth"
        if args.smoke
        else BEST_MODEL_PATH
    )

    report_dir = (
        REPORT_DIR / "smoke"
        if args.smoke
        else REPORT_DIR
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    set_seed(SEED)

    device = get_device()

    (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
        checkpoint_hash,
    ) = create_loaders(
        args.batch_size
    )

    positive_weight = (
        train_dataset.get_positive_weight()
    )

    model = create_model().to(
        device
    )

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
        patience=3,
        min_lr=0.000001,
    )

    print("DeepTrace AI - Video Model Training")
    print("=" * 72)

    print(
        f"Mode: "
        f"{'Smoke Test' if args.smoke else 'Full Training'}"
    )

    print("Architecture: EfficientNet-B0 + BiLSTM")
    print("Spatial Encoder: Frozen")
    print(f"Device: {device}")
    print(f"Training Videos: {len(train_dataset)}")
    print(f"Validation Videos: {len(val_dataset)}")
    print(f"Sequence Length: {SEQUENCE_LENGTH}")
    print(f"Spatial Feature Dimension: {FEATURE_DIM}")
    print(f"Hidden Size: {HIDDEN_SIZE}")
    print(f"BiLSTM Layers: {NUM_LSTM_LAYERS}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Maximum Epochs: {total_epochs}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Positive Class Weight: {positive_weight}")
    print("Optimizer: AdamW")
    print("Loss Function: BCEWithLogitsLoss")
    print("Gradient Clipping: 1.0")
    print("Checkpoint Metric: Validation ROC-AUC")
    print(f"Encoder SHA-256: {checkpoint_hash}")

    print("=" * 72)

    best_auc = float("-inf")
    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    training_start = time.perf_counter()

    for epoch in range(
        1,
        total_epochs + 1,
    ):
        epoch_start = time.perf_counter()

        current_lr = optimizer.param_groups[0]["lr"]

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
            total_epochs=total_epochs,
            optimizer=optimizer,
        )

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
            total_epochs=total_epochs,
        )

        val_auc = val_metrics["roc_auc"]

        if not math.isfinite(val_auc):
            raise RuntimeError(
                "Invalid validation ROC-AUC."
            )

        scheduler.step(
            val_auc
        )

        elapsed = (
            time.perf_counter()
            - epoch_start
        )

        print_epoch_results(
            epoch=epoch,
            total_epochs=total_epochs,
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
                for key, value
                in train_metrics.items()
            }
        )

        record.update(
            {
                f"val_{key}": value
                for key, value
                in val_metrics.items()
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
                checkpoint_hash=checkpoint_hash,
                output_path=model_path,
            )

            print(
                f"Best Model Saved | "
                f"Validation ROC-AUC: {best_auc:.4f}"
            )

        else:
            epochs_without_improvement += 1

            print(
                f"No Improvement: "
                f"{epochs_without_improvement}/"
                f"{EARLY_STOPPING_PATIENCE}"
            )

        save_history(
            history,
            report_dir,
        )

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):
            print(
                "Early Stopping Triggered"
            )
            break

    save_training_plots(
        history,
        report_dir,
    )

    total_duration = (
        time.perf_counter()
        - training_start
    )

    print("=" * 72)
    print("DeepTrace AI - Video Training Summary")
    print("=" * 72)

    print(
        f"Completed Epochs: {len(history)}"
    )

    print(
        f"Best Epoch: {best_epoch}"
    )

    print(
        f"Best Validation ROC-AUC: {best_auc:.4f}"
    )

    print(
        f"Total Training Duration: "
        f"{total_duration:.2f} seconds"
    )

    print(
        f"Best Model: {model_path.name}"
    )

    print(
        f"Training Reports: {report_dir}"
    )

    print("Video Model Training: COMPLETED")


if __name__ == "__main__":
    main()