import argparse
import csv
import hashlib
import json
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.audio.config import (
    BEST_MODEL_PATH,
    MODEL_DIR,
    REPORT_DIR,
    AUDIO_MANIFESTS,
    FEATURE_MANIFESTS,
    INPUT_CHANNELS,
    CONV_CHANNELS,
    POOL_OUTPUT_SIZE,
    CLASSIFIER_HIDDEN_SIZE,
    DROPOUT,
    N_MELS,
    SPECTROGRAM_FRAMES,
    BATCH_SIZE,
    NUM_WORKERS,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    EARLY_STOPPING_PATIENCE,
    SEED,
    CLASS_NAMES,
)

from ml.audio.dataset import DeepfakeAudioDataset
from ml.audio.model import create_model

from ml.audio.normalization import (
    AudioNormalizer,
    NORMALIZATION_PATH,
    get_feature_configuration,
)

from ml.audio.metrics import (
    aggregate_recording_predictions,
    calculate_audio_metrics,
)

from ml.utils.device import get_device
from ml.utils.seed import set_seed


ARCHITECTURE = "Log-Mel Spectrogram + 2D CNN"


def get_file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def create_loaders(batch_size, device):
    normalizer = AudioNormalizer()

    configuration = normalizer.configuration

    train_manifest_hash = get_file_hash(
        FEATURE_MANIFESTS["train"]
    )

    train_source_hash = get_file_hash(
        AUDIO_MANIFESTS["train"]
    )

    if (
        configuration["training_manifest_sha256"]
        != train_manifest_hash
    ):
        raise RuntimeError(
            "Training feature manifest hash mismatch."
        )

    if (
        configuration["training_source_manifest_sha256"]
        != train_source_hash
    ):
        raise RuntimeError(
            "Training source manifest hash mismatch."
        )

    train_dataset = DeepfakeAudioDataset(
        "train",
        normalizer=normalizer,
    )

    dev_dataset = DeepfakeAudioDataset(
        "dev",
        normalizer=normalizer,
    )

    generator = torch.Generator()

    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        generator=generator,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    return (
        train_dataset,
        dev_dataset,
        train_loader,
        dev_loader,
        normalizer,
    )


def run_epoch(
    model,
    loader,
    dataset,
    criterion,
    device,
    optimizer=None,
    description="Training",
):
    training = optimizer is not None

    model.train(training)

    mean_recording_weight = (
        dataset.get_recording_count()
        / len(dataset)
    )

    total_weighted_loss = 0.0
    total_recording_weight = 0.0

    all_labels = []
    all_scores = []
    all_indices = []

    progress = tqdm(
        loader,
        desc=description,
        leave=False,
    )

    for features, labels, weights, indices in progress:
        features = features.to(
            device,
            non_blocking=device.type == "cuda",
        )

        labels = labels.to(device)
        weights = weights.to(device)

        if optimizer is not None:
            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.set_grad_enabled(training):
            logits = model(features)

            individual_losses = criterion(
                logits,
                labels,
            )

            weighted_loss_sum = (
                individual_losses * weights
            ).sum()

            loss = weighted_loss_sum / (
                len(labels)
                * mean_recording_weight
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite audio training loss."
                )

            if optimizer is not None:
                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                    error_if_nonfinite=True,
                )

                optimizer.step()

        scores = torch.sigmoid(
            logits.detach()
        )

        batch_weighted_loss = float(
            weighted_loss_sum.detach().item()
        )

        batch_recording_weight = float(
            weights.sum().item()
        )

        total_weighted_loss += (
            batch_weighted_loss
        )

        total_recording_weight += (
            batch_recording_weight
        )

        all_labels.extend(
            labels.detach().cpu().tolist()
        )

        all_scores.extend(
            scores.cpu().tolist()
        )

        all_indices.extend(
            indices.cpu().tolist()
        )

        progress.set_postfix(
            loss=(
                f"{total_weighted_loss / total_recording_weight:.4f}"
            )
        )

    if not np.isclose(
        total_recording_weight,
        dataset.get_recording_count(),
        rtol=0,
        atol=0.05,
    ):
        raise RuntimeError(
            "Epoch recording weight mismatch."
        )

    (
        recording_labels,
        recording_scores,
        recording_predictions,
    ) = aggregate_recording_predictions(
        dataset.records,
        all_labels,
        all_scores,
        all_indices,
    )

    if len(recording_predictions) != dataset.get_recording_count():
        raise RuntimeError(
            "Recording prediction count mismatch."
        )

    metrics = calculate_audio_metrics(
        recording_labels,
        recording_scores,
        threshold=0.5,
    )

    metrics["loss"] = (
        total_weighted_loss
        / total_recording_weight
    )

    return metrics


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    metrics,
    positive_weight,
    normalizer,
    batch_size,
):
    checkpoint = {
        "architecture": ARCHITECTURE,
        "epoch": epoch,
        "model_state_dict": (
            model.state_dict()
        ),
        "optimizer_state_dict": (
            optimizer.state_dict()
        ),
        "scheduler_state_dict": (
            scheduler.state_dict()
        ),
        "development_metrics": metrics,
        "positive_weight": positive_weight,
        "threshold": 0.5,
        "selection_metric": "development_eer",
        "recording_aggregation": "mean_segment_sigmoid",
        "recording_balanced_loss": True,
        "normalization_sha256": get_file_hash(
            NORMALIZATION_PATH
        ),
        "normalization_configuration": (
            normalizer.configuration
        ),
        "feature_configuration": (
            get_feature_configuration()
        ),
        "training_manifest_sha256": get_file_hash(
            FEATURE_MANIFESTS["train"]
        ),
        "development_manifest_sha256": get_file_hash(
            FEATURE_MANIFESTS["dev"]
        ),
        "model_configuration": {
            "input_channels": INPUT_CHANNELS,
            "conv_channels": list(CONV_CHANNELS),
            "pool_output_size": list(POOL_OUTPUT_SIZE),
            "hidden_size": CLASSIFIER_HIDDEN_SIZE,
            "dropout": DROPOUT,
            "n_mels": N_MELS,
            "spectrogram_frames": SPECTROGRAM_FRAMES,
        },
        "batch_size": batch_size,
        "seed": SEED,
        "class_names": CLASS_NAMES,
    }

    temporary_path = path.with_suffix(
        ".tmp"
    )

    torch.save(
        checkpoint,
        temporary_path,
    )

    temporary_path.replace(path)


def save_history(history, output_dir):
    path = (
        output_dir / "training_history.csv"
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
            fieldnames=list(history[0]),
        )

        writer.writeheader()
        writer.writerows(history)

    temporary_path.replace(path)


def save_training_plots(history, output_dir):
    epochs = [
        row["epoch"]
        for row in history
    ]

    metrics = {
        "loss": "Weighted BCE Loss",
        "accuracy": "Recording-Level Accuracy",
        "balanced_accuracy": "Recording-Level Balanced Accuracy",
        "precision": "Recording-Level Precision",
        "recall": "Recording-Level Recall",
        "specificity": "Recording-Level Specificity",
        "f1": "Recording-Level F1 Score",
        "roc_auc": "Recording-Level ROC-AUC",
        "eer": "Recording-Level Equal Error Rate",
    }

    for metric, title in metrics.items():
        figure, axis = plt.subplots(
            figsize=(9, 6)
        )

        scale = (
            1.0 if metric == "loss"
            else 100.0
        )

        axis.plot(
            epochs,
            [
                row[f"train_{metric}"] * scale
                for row in history
            ],
            marker="o",
            label="Training",
        )

        axis.plot(
            epochs,
            [
                row[f"dev_{metric}"] * scale
                for row in history
            ],
            marker="s",
            label="Development",
        )

        axis.set_title(title)
        axis.set_xlabel("Epoch")

        axis.set_ylabel(
            "Loss"
            if metric == "loss"
            else "Percentage (%)"
        )

        axis.set_xticks(epochs)
        axis.grid(alpha=0.25)
        axis.legend()

        figure.tight_layout()

        figure.savefig(
            output_dir / f"{metric}.png",
            dpi=180,
            bbox_inches="tight",
        )

        plt.close(figure)

    figure, axis = plt.subplots(
        figsize=(9, 6)
    )

    axis.plot(
        epochs,
        [
            row["learning_rate"]
            for row in history
        ],
        marker="o",
    )

    axis.set_title(
        "Learning Rate Schedule"
    )

    axis.set_xlabel("Epoch")
    axis.set_ylabel("Learning Rate")
    axis.set_xticks(epochs)
    axis.set_yscale("log")
    axis.grid(alpha=0.25)

    figure.tight_layout()

    figure.savefig(
        output_dir / "learning_rate.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)


def print_epoch_metrics(train_metrics, dev_metrics):
    print("-" * 78)

    print(
        f"{'Metric':<28}"
        f"{'Training':>22}"
        f"{'Development':>22}"
    )

    print("-" * 78)

    metric_names = (
        "loss",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
        "eer",
    )

    for metric in metric_names:
        title = (
            "EER"
            if metric == "eer"
            else metric.replace("_", " ").title()
        )

        print(
            f"{title:<28}"
            f"{train_metrics[metric]:>22.6f}"
            f"{dev_metrics[metric]:>22.6f}"
        )

    print("-" * 78)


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

    if args.batch_size < 2:
        parser.error(
            "Batch size must be at least two."
        )

    epochs = (
        1 if args.smoke else args.epochs
    )

    set_seed(SEED)

    device = get_device()

    checkpoint_path = (
        MODEL_DIR / "mel_cnn_smoke.pth"
        if args.smoke
        else BEST_MODEL_PATH
    )

    output_dir = (
        REPORT_DIR / "smoke"
        if args.smoke
        else REPORT_DIR
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if checkpoint_path.exists():
        raise FileExistsError(
            f"Training checkpoint already exists: {checkpoint_path}"
        )

    (
        train_dataset,
        dev_dataset,
        train_loader,
        dev_loader,
        normalizer,
    ) = create_loaders(
        args.batch_size,
        device,
    )

    model = create_model().to(device)

    positive_weight = (
        train_dataset.get_positive_weight()
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            positive_weight,
            dtype=torch.float32,
            device=device,
        ),
        reduction="none",
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
    )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("DeepTrace AI - Audio Model Training")
    print("=" * 78)
    print(f"Architecture: {ARCHITECTURE}")
    print(f"Device: {device}")
    print(f"Mode: {'Smoke Test' if args.smoke else 'Full Training'}")
    print(f"Trainable Parameters: {total_parameters:,}")
    print(f"Training Recordings: {train_dataset.get_recording_count()}")
    print(f"Training Spectrograms: {len(train_dataset)}")
    print(f"Development Recordings: {dev_dataset.get_recording_count()}")
    print(f"Development Spectrograms: {len(dev_dataset)}")
    print(f"Training Batches: {len(train_loader)}")
    print(f"Development Batches: {len(dev_loader)}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Maximum Epochs: {epochs}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Weight Decay: {WEIGHT_DECAY}")
    print(f"Positive Class Weight: {positive_weight:.8f}")
    print("Recording-Balanced Loss: Enabled")
    print("Recording Aggregation: Mean Segment Score")
    print("Checkpoint Selection: Minimum Development EER")
    print("Evaluation Partition: Not Used")
    print("=" * 78)

    best_eer = float("inf")
    best_epoch = 0
    best_metrics = {}

    epochs_without_improvement = 0

    history = []

    training_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()

        current_lr = float(
            optimizer.param_groups[0]["lr"]
        )

        print("=" * 78)
        print(f"Epoch {epoch}/{epochs}")
        print(f"Learning Rate: {current_lr:.8f}")
        print("=" * 78)

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            dataset=train_dataset,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            description=f"Epoch {epoch} Training",
        )

        dev_metrics = run_epoch(
            model=model,
            loader=dev_loader,
            dataset=dev_dataset,
            criterion=criterion,
            device=device,
            optimizer=None,
            description=f"Epoch {epoch} Development",
        )

        development_eer = float(
            dev_metrics["eer"]
        )

        scheduler.step(
            development_eer
        )

        if development_eer < best_eer:
            best_eer = development_eer
            best_epoch = epoch
            best_metrics = dict(dev_metrics)

            epochs_without_improvement = 0

            save_checkpoint(
                path=checkpoint_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=dev_metrics,
                positive_weight=positive_weight,
                normalizer=normalizer,
                batch_size=args.batch_size,
            )

            checkpoint_message = (
                "Best Checkpoint Updated"
            )

        else:
            epochs_without_improvement += 1

            checkpoint_message = (
                "No Development EER Improvement"
            )

        epoch_duration = (
            time.perf_counter() - epoch_start
        )

        row = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "epoch_seconds": epoch_duration,
        }

        row.update(
            {
                f"train_{key}": value
                for key, value in train_metrics.items()
            }
        )

        row.update(
            {
                f"dev_{key}": value
                for key, value in dev_metrics.items()
            }
        )

        history.append(row)

        save_history(
            history,
            output_dir,
        )

        print_epoch_metrics(
            train_metrics,
            dev_metrics,
        )

        print(
            f"Training EER: "
            f"{train_metrics['eer'] * 100:.4f}%"
        )

        print(
            f"Development EER: "
            f"{development_eer * 100:.4f}%"
        )

        print(
            f"Best Development EER: "
            f"{best_eer * 100:.4f}%"
        )

        print(f"Best Epoch: {best_epoch}")
        print(f"Epoch Duration: {epoch_duration:.3f}s")
        print(f"Checkpoint Status: {checkpoint_message}")

        print(
            f"Early Stopping Counter: "
            f"{epochs_without_improvement}/"
            f"{EARLY_STOPPING_PATIENCE}"
        )

        print(
            f"Next Learning Rate: "
            f"{optimizer.param_groups[0]['lr']:.8f}"
        )

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):
            print("Early Stopping: TRIGGERED")
            break

    save_training_plots(
        history,
        output_dir,
    )

    elapsed = (
        time.perf_counter()
        - training_start
    )

    summary = {
        "architecture": ARCHITECTURE,
        "mode": (
            "smoke" if args.smoke
            else "full"
        ),
        "device": str(device),
        "trainable_parameters": total_parameters,
        "training_recordings": (
            train_dataset.get_recording_count()
        ),
        "development_recordings": (
            dev_dataset.get_recording_count()
        ),
        "training_spectrograms": len(train_dataset),
        "development_spectrograms": len(dev_dataset),
        "completed_epochs": len(history),
        "maximum_epochs": epochs,
        "best_epoch": best_epoch,
        "best_development_eer": best_eer,
        "best_development_metrics": best_metrics,
        "positive_class_weight": positive_weight,
        "checkpoint_filename": checkpoint_path.name,
        "total_training_seconds": elapsed,
        "selection_metric": "development_eer",
        "evaluation_partition_used": False,
    }

    summary_path = (
        output_dir / "training_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False,
        )

    print("=" * 78)
    print("Audio Model Training Summary")
    print("=" * 78)
    print(f"Completed Epochs: {len(history)}")
    print(f"Best Epoch: {best_epoch}")
    print(f"Best Development EER: {best_eer * 100:.4f}%")

    print(
        f"Best Development ROC-AUC: "
        f"{best_metrics['roc_auc'] * 100:.4f}%"
    )

    print(
        f"Best Development Accuracy: "
        f"{best_metrics['accuracy'] * 100:.4f}%"
    )

    print(
        f"Best Development Balanced Accuracy: "
        f"{best_metrics['balanced_accuracy'] * 100:.4f}%"
    )

    print(f"Total Training Duration: {elapsed:.3f}s")
    print(f"Total Training Minutes: {elapsed / 60:.3f}")
    print(f"Best Checkpoint: {checkpoint_path}")
    print(f"Training Reports: {output_dir}")
    print("Audio Model Training: COMPLETED")


if __name__ == "__main__":
    main()