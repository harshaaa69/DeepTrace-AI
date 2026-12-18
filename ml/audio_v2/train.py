import argparse
import json
import math
import time

from pathlib import Path

import numpy as np
import torch

from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from ml.utils.device import get_device
from ml.utils.seed import set_seed

from ml.audio.metrics import (
    aggregate_recording_predictions,
    calculate_audio_metrics,
)

from ml.audio_v2.config import (
    ROOT,
    MODEL_DIR,
    REPORT_DIR,
    SEED,
)

from ml.audio_v2.compute_normalization import (
    FOLD_NAMES,
    REPRESENTATIONS,
)

from ml.audio_v2.dataloader import (
    create_audio_v2_loaders,
)

from ml.audio_v2.augmented_dataset import (
    AugmentedAudioV2Dataset,
)

from ml.audio_v2.augmentation import (
    AUGMENTATION_PROBABILITY,
    get_augmentation_configuration,
)

from ml.audio_v2.model import (
    create_model,
    get_model_configuration,
)


BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.0001
PATIENCE = 6
GRADIENT_CLIP = 1.0
SMOKE_BATCHES = 20


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="DeepTrace AI Audio V2 Training"
    )

    parser.add_argument(
        "--fold",
        choices=FOLD_NAMES,
        default="holdout_A01",
    )

    parser.add_argument(
        "--representation",
        choices=REPRESENTATIONS,
        default="log_mel",
    )

    parser.add_argument(
        "--augmentation",
        action="store_true",
    )

    parser.add_argument(
        "--augmentation-probability",
        type=float,
        default=AUGMENTATION_PROBABILITY,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=LEARNING_RATE,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=PATIENCE,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    return parser.parse_args()


def resolve_device(requested):
    if requested == "auto":
        return torch.device(get_device())

    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable.")

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")

    return torch.device(requested)


def validate_arguments(args):
    if args.batch_size <= 0:
        raise ValueError("Invalid batch size.")

    if args.epochs <= 0:
        raise ValueError("Invalid epoch count.")

    if args.patience <= 0:
        raise ValueError("Invalid patience.")

    if args.learning_rate <= 0:
        raise ValueError("Invalid learning rate.")

    if args.seed < 0:
        raise ValueError("Invalid seed.")

    if not 0 <= args.augmentation_probability <= 1:
        raise ValueError("Invalid augmentation probability.")


def write_json(path, data):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(".tmp")

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary.replace(path)


def save_checkpoint(path, checkpoint):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(".tmp")

    torch.save(
        checkpoint,
        temporary,
    )

    temporary.replace(path)


def calculate_mean_recording_weight(dataset):
    return (
        dataset.get_recording_count()
        / len(dataset)
    )


def calculate_weighted_loss(
    logits,
    labels,
    weights,
    criterion,
    mean_recording_weight,
):
    losses = criterion(
        logits,
        labels,
    )

    return (
        (losses * weights).sum()
        / (labels.numel() * mean_recording_weight)
    )


def train_epoch(
    model,
    loader,
    dataset,
    optimizer,
    criterion,
    device,
    epoch,
    smoke=False,
):
    model.train()

    if isinstance(
        dataset,
        AugmentedAudioV2Dataset,
    ):
        dataset.set_epoch(epoch)

    mean_weight = calculate_mean_recording_weight(
        dataset
    )

    total_loss = 0.0
    total_segments = 0
    correct_segments = 0
    processed_batches = 0

    start = time.perf_counter()

    batch_limit = (
        min(SMOKE_BATCHES, len(loader))
        if smoke
        else len(loader)
    )

    progress = tqdm(
        loader,
        total=batch_limit,
        desc=f"Training Epoch {epoch + 1}",
        leave=True,
    )

    for features, masks, labels, weights, _ in progress:
        features = features.to(device)
        masks = masks.to(device)
        labels = labels.to(device)
        weights = weights.to(device)

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(
            features,
            masks,
        )

        loss = calculate_weighted_loss(
            logits,
            labels,
            weights,
            criterion,
            mean_weight,
        )

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Non-finite training loss."
            )

        loss.backward()

        gradient_norm = nn.utils.clip_grad_norm_(
            model.parameters(),
            GRADIENT_CLIP,
            error_if_nonfinite=True,
        )

        optimizer.step()

        count = labels.numel()

        total_loss += loss.item() * count
        total_segments += count

        predictions = (
            logits.detach() >= 0
        ).float()

        correct_segments += int(
            (predictions == labels).sum().item()
        )

        processed_batches += 1

        progress.set_postfix(
            loss=f"{total_loss / total_segments:.5f}",
            grad=f"{gradient_norm.item():.4f}",
        )

        if processed_batches >= batch_limit:
            break

    progress.close()

    if total_segments == 0:
        raise RuntimeError(
            "No training segments processed."
        )

    if not smoke and total_segments != len(dataset):
        raise RuntimeError(
            "Incomplete training epoch."
        )

    statistics = None

    if isinstance(
        dataset,
        AugmentedAudioV2Dataset,
    ):
        statistics = dataset.get_statistics()

        if statistics["requested_segments"] != total_segments:
            raise RuntimeError(
                "Augmentation segment count mismatch."
            )

    elapsed = time.perf_counter() - start

    return {
        "loss": total_loss / total_segments,
        "segment_accuracy": (
            correct_segments / total_segments
        ),
        "processed_segments": total_segments,
        "processed_batches": processed_batches,
        "augmentation_statistics": statistics,
        "duration_seconds": elapsed,
        "segments_per_second": (
            total_segments / max(elapsed, 1e-8)
        ),
    }


@torch.inference_mode()
def validate_epoch(
    model,
    loader,
    dataset,
    criterion,
    device,
):
    model.eval()

    mean_weight = calculate_mean_recording_weight(
        dataset
    )

    total_loss = 0.0
    total_segments = 0

    all_labels = []
    all_scores = []
    all_indices = []

    start = time.perf_counter()

    progress = tqdm(
        loader,
        desc="Validation",
        leave=True,
    )

    for features, masks, labels, weights, indices in progress:
        features = features.to(device)
        masks = masks.to(device)
        labels = labels.to(device)
        weights = weights.to(device)

        logits = model(
            features,
            masks,
        )

        loss = calculate_weighted_loss(
            logits,
            labels,
            weights,
            criterion,
            mean_weight,
        )

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Non-finite validation loss."
            )

        probabilities = torch.sigmoid(
            logits
        )

        count = labels.numel()

        total_loss += loss.item() * count
        total_segments += count

        all_labels.extend(
            labels.cpu().numpy().tolist()
        )

        all_scores.extend(
            probabilities.cpu().numpy().tolist()
        )

        all_indices.extend(
            indices.cpu().numpy().tolist()
        )

    if total_segments != len(dataset):
        raise RuntimeError(
            "Incomplete validation coverage."
        )

    recording_labels, recording_scores, _ = (
        aggregate_recording_predictions(
            dataset.records,
            np.asarray(all_labels),
            np.asarray(all_scores),
            np.asarray(all_indices),
        )
    )

    if len(recording_labels) != dataset.get_recording_count():
        raise RuntimeError(
            "Incomplete recording-level validation."
        )

    metrics = calculate_audio_metrics(
        recording_labels,
        recording_scores,
        threshold=0.5,
    )

    if not math.isfinite(float(metrics["eer"])):
        raise RuntimeError(
            "Invalid validation EER."
        )

    return {
        "loss": total_loss / total_segments,
        "recordings": len(recording_labels),
        "segments": total_segments,
        "metrics": metrics,
        "duration_seconds": (
            time.perf_counter() - start
        ),
    }


def print_epoch_summary(
    epoch,
    training,
    validation,
    learning_rate,
):
    metrics = validation["metrics"]

    print("=" * 78)
    print(f"Epoch: {epoch + 1}")
    print(f"Training Loss: {training['loss']:.6f}")
    print(f"Validation Loss: {validation['loss']:.6f}")

    print(
        f"Training Segment Accuracy: "
        f"{training['segment_accuracy'] * 100:.4f}%"
    )

    print(
        f"Validation Recording Accuracy: "
        f"{metrics['accuracy'] * 100:.4f}%"
    )

    print(
        f"Validation Balanced Accuracy: "
        f"{metrics['balanced_accuracy'] * 100:.4f}%"
    )

    print(
        f"Validation ROC-AUC: "
        f"{metrics['roc_auc'] * 100:.4f}%"
    )

    print(
        f"Validation EER: "
        f"{metrics['eer'] * 100:.4f}%"
    )

    print(
        f"Validation EER Threshold: "
        f"{metrics['eer_threshold']:.8f}"
    )

    print(
        f"Training Duration: "
        f"{training['duration_seconds']:.3f}s"
    )

    print(
        f"Validation Duration: "
        f"{validation['duration_seconds']:.3f}s"
    )

    print(
        f"Training Throughput: "
        f"{training['segments_per_second']:.2f} segments/s"
    )

    print(f"Learning Rate: {learning_rate:.8f}")

    if training["augmentation_statistics"] is not None:
        print(
            f"Augmentation Statistics: "
            f"{training['augmentation_statistics']}"
        )

    print("=" * 78)


def main():
    args = parse_arguments()

    validate_arguments(args)

    set_seed(args.seed)

    device = resolve_device(
        args.device
    )

    mode = (
        "augmented"
        if args.augmentation
        else "standard"
    )

    experiment = (
        f"{args.representation}_{mode}"
    )

    if args.smoke:
        experiment = (
            f"{experiment}_smoke"
        )

    model_directory = (
        MODEL_DIR
        / args.fold
        / experiment
    )

    report_directory = (
        REPORT_DIR
        / "training"
        / args.fold
        / experiment
    )

    checkpoint_path = (
        model_directory / "best_model.pth"
    )

    history_path = (
        report_directory / "training_history.json"
    )

    if checkpoint_path.exists() or history_path.exists():
        raise FileExistsError(
            f"Experiment output already exists: {experiment}"
        )

    (
        training_loader,
        validation_loader,
        training_dataset,
        validation_dataset,
    ) = create_audio_v2_loaders(
        fold_name=args.fold,
        representation=args.representation,
        device=device,
        batch_size=args.batch_size,
        num_workers=0,
        seed=args.seed,
        augmentation=args.augmentation,
        augmentation_probability=args.augmentation_probability,
    )

    model = create_model(
        args.representation
    ).to(device)

    positive_weight = (
        training_dataset.get_positive_weight()
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            positive_weight,
            dtype=torch.float32,
            device=device,
        ),
        reduction="none",
    )

    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
    )

    epochs = (
        min(args.epochs, 2)
        if args.smoke
        else args.epochs
    )

    configuration = {
        "fold": args.fold,
        "representation": args.representation,
        "experiment": experiment,
        "smoke": args.smoke,
        "device": str(device),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "epochs": epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": WEIGHT_DECAY,
        "patience": args.patience,
        "gradient_clip": GRADIENT_CLIP,
        "positive_class_weight": positive_weight,
        "augmentation_enabled": args.augmentation,
        "augmentation_probability": (
            args.augmentation_probability
            if args.augmentation
            else 0.0
        ),
        "augmentation_configuration": (
            get_augmentation_configuration()
            if args.augmentation
            else None
        ),
        "model_configuration": (
            get_model_configuration(
                args.representation
            )
        ),
        "normalization_configuration": (
            training_dataset.normalizer.configuration
        ),
        "fold_configuration": (
            training_dataset.fold_configuration
        ),
        "training_recordings": (
            training_dataset.get_recording_count()
        ),
        "validation_recordings": (
            validation_dataset.get_recording_count()
        ),
        "training_segments": len(training_dataset),
        "validation_segments": len(validation_dataset),
        "selection_metric": "validation_eer",
        "recording_aggregation": "mean_segment_sigmoid",
        "recording_balanced_loss": True,
        "evaluation_partition_used": False,
    }

    print("DeepTrace AI - Audio V2 Training")
    print("=" * 78)
    print(f"Fold: {args.fold}")
    print(f"Representation: {args.representation}")
    print(f"Device: {device}")
    print(f"Smoke Mode: {args.smoke}")
    print(f"Augmentation: {args.augmentation}")
    print(f"Epochs: {epochs}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Positive Class Weight: {positive_weight:.8f}")

    print(
        f"Training Recordings: "
        f"{training_dataset.get_recording_count()}"
    )

    print(
        f"Validation Recordings: "
        f"{validation_dataset.get_recording_count()}"
    )

    print(f"Training Segments: {len(training_dataset)}")
    print(f"Validation Segments: {len(validation_dataset)}")

    print(
        f"Training Attacks: "
        f"{training_dataset.fold_configuration['separation']['training_attacks']}"
    )

    print(
        f"Validation Attacks: "
        f"{validation_dataset.fold_configuration['separation']['validation_attacks']}"
    )

    print(
        f"Model Parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    print("Evaluation Partition Used: False")
    print("=" * 78)

    write_json(
        report_directory / "training_config.json",
        configuration,
    )

    history = []
    best_eer = float("inf")
    best_epoch = None
    best_metrics = None
    epochs_without_improvement = 0

    start = time.perf_counter()

    for epoch in range(epochs):
        learning_rate = optimizer.param_groups[0]["lr"]

        training = train_epoch(
            model,
            training_loader,
            training_dataset,
            optimizer,
            criterion,
            device,
            epoch,
            smoke=args.smoke,
        )

        validation = validate_epoch(
            model,
            validation_loader,
            validation_dataset,
            criterion,
            device,
        )

        current_eer = float(
            validation["metrics"]["eer"]
        )

        scheduler.step(current_eer)

        improved = current_eer < best_eer

        if improved:
            best_eer = current_eer
            best_epoch = epoch + 1
            best_metrics = validation["metrics"]
            epochs_without_improvement = 0

            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "configuration": configuration,
                "validation_metrics": best_metrics,
                "validation_eer": best_eer,
                "threshold": 0.5,
                "smoke": args.smoke,
            }

            save_checkpoint(
                checkpoint_path,
                checkpoint,
            )

            print("Best Model Checkpoint: SAVED")

        else:
            epochs_without_improvement += 1

        history.append(
            {
                "epoch": epoch + 1,
                "learning_rate": learning_rate,
                "training": training,
                "validation": validation,
                "checkpoint_improved": improved,
            }
        )

        write_json(
            history_path,
            history,
        )

        print_epoch_summary(
            epoch,
            training,
            validation,
            learning_rate,
        )

        if epochs_without_improvement >= args.patience:
            print("Early Stopping: TRIGGERED")
            break

    elapsed = time.perf_counter() - start

    summary = {
        "fold": args.fold,
        "representation": args.representation,
        "experiment": experiment,
        "smoke": args.smoke,
        "completed_epochs": len(history),
        "best_epoch": best_epoch,
        "best_validation_eer": best_eer,
        "best_validation_metrics": best_metrics,
        "checkpoint": str(
            checkpoint_path.relative_to(ROOT)
        ),
        "training_duration_seconds": elapsed,
        "evaluation_partition_used": False,
        "status": "completed",
    }

    write_json(
        report_directory / "training_summary.json",
        summary,
    )

    print("=" * 78)
    print("Audio V2 Training Summary")
    print("=" * 78)
    print(f"Completed Epochs: {len(history)}")
    print(f"Best Epoch: {best_epoch}")
    print(f"Best Validation EER: {best_eer * 100:.4f}%")
    print(f"Total Duration: {elapsed:.3f}s")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Reports: {report_directory}")
    print("Evaluation Partition Used: False")
    print("Audio V2 Training: COMPLETED")


if __name__ == "__main__":
    main()