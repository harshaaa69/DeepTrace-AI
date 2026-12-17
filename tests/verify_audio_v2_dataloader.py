import argparse
import time

import numpy as np
import torch

from ml.utils.device import get_device

from ml.audio_v2.config import (
    SPECTROGRAM_FRAMES,
    HOP_LENGTH,
    SEED,
)

from ml.audio_v2.compute_normalization import (
    FOLD_NAMES,
    REPRESENTATIONS,
)

from ml.audio_v2.normalization import (
    FEATURE_DIMENSIONS,
)

from ml.audio_v2.dataset import (
    DeepfakeAudioV2Dataset,
)

from ml.audio_v2.dataloader import (
    create_audio_v2_loaders,
)


BATCH_SIZE = 32


def verify_batch(
    batch,
    dataset,
    representation,
    device,
):
    (
        features,
        masks,
        labels,
        weights,
        indices,
    ) = batch

    batch_count = len(labels)

    expected_shape = (
        batch_count,
        1,
        FEATURE_DIMENSIONS[representation],
        SPECTROGRAM_FRAMES,
    )

    assert features.shape == expected_shape

    assert masks.shape == (
        batch_count,
        SPECTROGRAM_FRAMES,
    )

    assert labels.shape == (batch_count,)

    assert weights.shape == (batch_count,)

    assert indices.shape == (batch_count,)

    assert features.dtype == torch.float32

    assert masks.dtype == torch.bool

    assert labels.dtype == torch.float32

    assert weights.dtype == torch.float32

    assert indices.dtype == torch.int64

    assert torch.isfinite(features).all()

    assert torch.isfinite(weights).all()

    assert torch.all(weights > 0)

    assert torch.all(weights <= 1)

    assert torch.all(
        (labels == 0) | (labels == 1)
    )

    assert len(torch.unique(indices)) == batch_count

    for offset, index in enumerate(
        indices.tolist()
    ):
        metadata = dataset.get_record_metadata(
            index
        )

        expected_label = int(
            metadata["label"]
        )

        expected_weight = float(
            metadata["recording_weight"]
        )

        valid_samples = int(
            metadata["valid_samples"]
        )

        expected_mask = (
            torch.arange(SPECTROGRAM_FRAMES)
            * HOP_LENGTH
            < valid_samples
        )

        assert labels[offset].item() == expected_label

        assert np.isclose(
            weights[offset].item(),
            expected_weight,
            rtol=0,
            atol=1e-7,
        )

        assert torch.equal(
            masks[offset],
            expected_mask,
        )

        assert torch.all(
            features[offset, :, :, ~masks[offset]]
            == 0
        )

    device_features = features.to(device)

    device_masks = masks.to(device)

    device_labels = labels.to(device)

    device_weights = weights.to(device)

    masked_features = (
        device_features
        * device_masks[:, None, None, :]
    )

    assert torch.isfinite(
        masked_features
    ).all().item()

    assert torch.isfinite(
        device_labels
    ).all().item()

    assert torch.isfinite(
        device_weights
    ).all().item()

    print(f"Feature Batch Shape: {tuple(features.shape)}")
    print(f"Mask Batch Shape: {tuple(masks.shape)}")
    print(f"Label Batch Shape: {tuple(labels.shape)}")
    print(f"Weight Batch Shape: {tuple(weights.shape)}")
    print(f"Index Batch Shape: {tuple(indices.shape)}")

    print(
        f"Bona Fide Samples: "
        f"{int((labels == 0).sum().item())}"
    )

    print(
        f"Spoof Samples: "
        f"{int((labels == 1).sum().item())}"
    )

    print("Feature Dimensions: PASSED")
    print("Metadata Alignment: PASSED")
    print("Recording Weights: PASSED")
    print("Valid-Frame Masks: PASSED")
    print("Normalized Padding: PASSED")
    print("Device Transfer and Computation: PASSED")


def verify_reproducibility(
    dataset,
):
    indices = np.linspace(
        0,
        len(dataset) - 1,
        num=10,
        dtype=np.int64,
    )

    for index in indices:
        first = dataset[int(index)]

        second = dataset[int(index)]

        for position in range(4):
            assert torch.equal(
                first[position],
                second[position],
            )

        assert first[4] == second[4]

    print("Dataset Reproducibility: PASSED")


def verify_recording_weights(
    dataset,
):
    weights = {}

    for record in dataset.records:
        audio_id = record["audio_id"]

        weight = float(
            record["recording_weight"]
        )

        weights[audio_id] = (
            weights.get(audio_id, 0.0)
            + weight
        )

    assert len(weights) == dataset.get_recording_count()

    assert all(
        np.isclose(
            weight,
            1.0,
            rtol=0,
            atol=1e-8,
        )
        for weight in weights.values()
    )

    print(
        f"Total Recording Weight: "
        f"{sum(weights.values()):.6f}"
    )

    print("Full Recording Weight Coverage: PASSED")


def verify_partition_separation(
    training_dataset,
    validation_dataset,
):
    for field in (
        "audio_id",
        "speaker_id",
        "audio_sha256",
    ):
        training = {
            record[field]
            for record in training_dataset.records
        }

        validation = {
            record[field]
            for record in validation_dataset.records
        }

        assert not training.intersection(
            validation
        )

    if training_dataset.fold_name != "full":
        training_attacks = {
            record["attack_id"]
            for record in training_dataset.records
            if int(record["label"]) == 1
        }

        validation_attacks = {
            record["attack_id"]
            for record in validation_dataset.records
            if int(record["label"]) == 1
        }

        assert not training_attacks.intersection(
            validation_attacks
        )

        print("Attack Separation: PASSED")

    print("Recording Separation: PASSED")
    print("Speaker Separation: PASSED")
    print("Waveform Separation: PASSED")


def verify_invalid_inputs():
    cases = (
        ("invalid_fold", "log_mel", "train"),
        ("full", "invalid_representation", "train"),
        ("full", "lfcc", "eval"),
    )

    for fold, representation, partition in cases:
        try:
            DeepfakeAudioV2Dataset(
                fold_name=fold,
                representation=representation,
                partition=partition,
            )

        except ValueError:
            continue

        raise RuntimeError(
            "Invalid dataset configuration accepted."
        )

    print("Invalid Configuration Rejection: PASSED")


def verify_configuration(
    fold_name,
    representation,
    device,
):
    print("=" * 78)
    print(f"Fold: {fold_name}")
    print(f"Representation: {representation}")

    (
        training_loader,
        validation_loader,
        training_dataset,
        validation_dataset,
    ) = create_audio_v2_loaders(
        fold_name=fold_name,
        representation=representation,
        device=device,
        batch_size=BATCH_SIZE,
        num_workers=0,
        seed=SEED,
    )

    print(
        f"Training Recordings: "
        f"{training_dataset.get_recording_count()}"
    )

    print(
        f"Validation Recordings: "
        f"{validation_dataset.get_recording_count()}"
    )

    print(
        f"Training Segments: "
        f"{len(training_dataset)}"
    )

    print(
        f"Validation Segments: "
        f"{len(validation_dataset)}"
    )

    print(
        f"Training Class Counts: "
        f"{training_dataset.get_recording_class_counts()}"
    )

    print(
        f"Training Positive Class Weight: "
        f"{training_dataset.get_positive_weight():.8f}"
    )

    verify_partition_separation(
        training_dataset,
        validation_dataset,
    )

    verify_recording_weights(
        training_dataset
    )

    verify_recording_weights(
        validation_dataset
    )

    verify_reproducibility(
        training_dataset
    )

    print("-" * 78)
    print("Training Batch Verification")

    training_batch = next(
        iter(training_loader)
    )

    verify_batch(
        training_batch,
        training_dataset,
        representation,
        device,
    )

    print("-" * 78)
    print("Validation Batch Verification")

    validation_batch = next(
        iter(validation_loader)
    )

    verify_batch(
        validation_batch,
        validation_dataset,
        representation,
        device,
    )

    validation_indices = validation_batch[4]

    expected_indices = torch.arange(
        len(validation_indices)
    )

    assert torch.equal(
        validation_indices,
        expected_indices,
    )

    print("Validation Ordering: PASSED")

    for invalid_index in (
        -1,
        len(training_dataset),
    ):
        try:
            training_dataset[invalid_index]

        except IndexError:
            continue

        raise RuntimeError(
            "Invalid dataset index accepted."
        )

    print("Dataset Index Bounds: PASSED")
    print("DataLoader Configuration: PASSED")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    start_time = time.perf_counter()

    device = get_device()

    print("DeepTrace AI - Audio V2 DataLoader Verification")
    print("=" * 78)

    print(
        f"Mode: "
        f"{'Smoke Test' if args.smoke else 'Full Verification'}"
    )

    print(f"Device: {device}")
    print(f"Batch Size: {BATCH_SIZE}")
    print("Feature Loading: Memory Mapped")
    print("Normalization: Fold Specific")
    print("Training Shuffle: Enabled")
    print("Validation Shuffle: Disabled")
    print("Evaluation Partition: Excluded")

    if args.smoke:
        folds = (
            "holdout_A01",
        )

    else:
        folds = FOLD_NAMES

    verified = 0

    for fold_name in folds:
        for representation in REPRESENTATIONS:
            verify_configuration(
                fold_name,
                representation,
                device,
            )

            verified += 1

    print("=" * 78)

    verify_invalid_inputs()

    elapsed = (
        time.perf_counter() - start_time
    )

    print("=" * 78)
    print("Audio V2 DataLoader Verification Summary")
    print("=" * 78)
    print(f"Verified Configurations: {verified}")
    print(f"Verified Training Datasets: {verified}")
    print(f"Verified Validation Datasets: {verified}")
    print(f"Verified Batches: {verified * 2}")
    print(f"Device: {device}")
    print("Evaluation Partition Used: False")
    print(f"Total Duration: {elapsed:.3f}s")
    print("Audio V2 DataLoader Verification: PASSED")


if __name__ == "__main__":
    main()