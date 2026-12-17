import time

import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader

from ml.audio.config import (
    BATCH_SIZE,
    NUM_WORKERS,
    N_MELS,
    SPECTROGRAM_FRAMES,
    INPUT_CHANNELS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    SEED,
)

from ml.audio.dataset import DeepfakeAudioDataset
from ml.audio.model import create_model

from ml.audio.normalization import (
    get_valid_frame_count,
)

from ml.utils.device import get_device
from ml.utils.seed import set_seed


EXPECTED_RECORDINGS = {
    "train": 25380,
    "dev": 24844,
    "eval": 71237,
}

EXPECTED_SEGMENTS = {
    "train": 34036,
    "dev": 34047,
    "eval": 91386,
}


def verify_dataset(split):
    dataset = DeepfakeAudioDataset(
        split
    )

    assert len(dataset) == EXPECTED_SEGMENTS[split]

    assert (
        dataset.get_recording_count()
        == EXPECTED_RECORDINGS[split]
    )

    features, label, weight, index = dataset[0]

    assert features.shape == (
        INPUT_CHANNELS,
        N_MELS,
        SPECTROGRAM_FRAMES,
    )

    assert features.dtype == torch.float32
    assert label.dtype == torch.float32
    assert weight.dtype == torch.float32

    assert torch.isfinite(features).all()

    assert label.item() in (0.0, 1.0)

    assert 0 < weight.item() <= 1

    assert index == 0

    metadata = dataset.get_record_metadata(
        index
    )

    valid_frames = get_valid_frame_count(
        int(metadata["valid_samples"])
    )

    assert torch.all(
        features[:, :, valid_frames:] == 0
    )

    assert isinstance(
        dataset.get_array(),
        np.memmap,
    )

    print("=" * 72)
    print(f"Dataset Split: {split.upper()}")
    print(f"Recordings: {dataset.get_recording_count()}")
    print(f"Spectrograms: {len(dataset)}")

    print(
        f"Recording Class Distribution: "
        f"{dict(dataset.get_recording_class_counts())}"
    )

    print(
        f"Segment Class Distribution: "
        f"{dict(dataset.get_segment_class_counts())}"
    )

    print(
        f"Sample Shape: "
        f"{tuple(features.shape)}"
    )

    print(f"Sample Type: {features.dtype}")
    print("Memory Mapping: PASSED")
    print("Padding Mask: PASSED")
    print("Dataset Verification: PASSED")

    return dataset


def verify_dataloader(dataset):
    generator = torch.Generator()

    generator.manual_seed(
        SEED
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        generator=generator,
    )

    features, labels, weights, indices = next(
        iter(loader)
    )

    assert features.shape == (
        BATCH_SIZE,
        INPUT_CHANNELS,
        N_MELS,
        SPECTROGRAM_FRAMES,
    )

    assert labels.shape == (
        BATCH_SIZE,
    )

    assert weights.shape == (
        BATCH_SIZE,
    )

    assert indices.shape == (
        BATCH_SIZE,
    )

    assert torch.isfinite(features).all()
    assert torch.isfinite(weights).all()

    assert torch.all(
        (labels == 0) | (labels == 1)
    )

    assert torch.all(
        (weights > 0) & (weights <= 1)
    )

    print("=" * 72)
    print("Audio DataLoader Verification")
    print("=" * 72)
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Feature Shape: {tuple(features.shape)}")
    print(f"Label Shape: {tuple(labels.shape)}")
    print(f"Weight Shape: {tuple(weights.shape)}")
    print(f"Index Shape: {tuple(indices.shape)}")
    print(f"Batch Data Type: {features.dtype}")

    print(
        f"Batch Bona fide Samples: "
        f"{int((labels == 0).sum().item())}"
    )

    print(
        f"Batch Spoof Samples: "
        f"{int((labels == 1).sum().item())}"
    )

    print("Audio DataLoader Verification: PASSED")

    return features, labels, weights


def verify_model(
    dataset,
    features,
    labels,
    weights,
    device,
):
    model = create_model().to(
        device
    )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    features = features.to(device)
    labels = labels.to(device)
    weights = weights.to(device)

    model.eval()

    with torch.inference_mode():
        encoded = model.extract_features(
            features
        )

        logits = model(features)

        scores = model.predict_proba(
            features
        )

    assert encoded.shape == (
        BATCH_SIZE,
        2560,
    )

    assert logits.shape == (
        BATCH_SIZE,
    )

    assert scores.shape == (
        BATCH_SIZE,
    )

    assert torch.isfinite(encoded).all()
    assert torch.isfinite(logits).all()
    assert torch.isfinite(scores).all()

    assert torch.all(
        (scores >= 0) & (scores <= 1)
    )

    print("=" * 72)
    print("2D CNN Architecture Verification")
    print("=" * 72)
    print(f"Device: {device}")
    print(f"Total Parameters: {total_parameters:,}")
    print(f"Trainable Parameters: {trainable_parameters:,}")
    print(f"Encoded Features: {tuple(encoded.shape)}")
    print(f"Logit Shape: {tuple(logits.shape)}")
    print(f"Score Shape: {tuple(scores.shape)}")

    print(
        f"Minimum Score: "
        f"{scores.min().item():.6f}"
    )

    print(
        f"Maximum Score: "
        f"{scores.max().item():.6f}"
    )

    print("CNN Forward Pass: PASSED")

    model.train()

    positive_weight = (
        dataset.get_positive_weight()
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

    classifier = model.classifier[-1]

    if not isinstance(
        classifier,
        nn.Linear,
    ):
        raise TypeError(
            "Expected a linear classification head."
        )

    initial_weights = (
        classifier.weight.detach().clone()
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    logits = model(features)

    individual_losses = criterion(
        logits,
        labels,
    )

    loss = (
        individual_losses * weights
    ).sum() / weights.sum()

    if not torch.isfinite(loss):
        raise RuntimeError(
            "Non-finite training loss."
        )

    loss.backward()

    gradient_count = 0

    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue

        gradient = parameter.grad

        if gradient is None:
            raise RuntimeError(
                "Missing trainable parameter gradient."
            )

        if not torch.isfinite(gradient).all():
            raise RuntimeError(
                "Non-finite training gradient."
            )

        gradient_count += 1

    classifier_gradient = classifier.weight.grad

    if classifier_gradient is None:
        raise RuntimeError(
            "Missing classifier gradient."
        )

    gradient_norm = (
        classifier_gradient.norm().item()
    )

    assert gradient_norm > 0

    optimizer.step()

    updated_weights = (
        classifier.weight.detach()
    )

    weight_difference = (
        updated_weights - initial_weights
    ).abs().max().item()

    assert weight_difference > 0

    print("=" * 72)
    print("CNN Training Compatibility")
    print("=" * 72)

    print(
        f"Positive Class Weight: "
        f"{positive_weight:.8f}"
    )

    print(
        f"Recording-Balanced Loss: "
        f"{loss.item():.6f}"
    )

    print(
        f"Classifier Gradient Norm: "
        f"{gradient_norm:.8f}"
    )

    print(
        f"Maximum Weight Update: "
        f"{weight_difference:.8f}"
    )

    print(
        f"Parameter Tensors With Gradients: "
        f"{gradient_count}"
    )

    print("Backward Pass: PASSED")
    print("Optimizer Step: PASSED")
    print("CNN Training Compatibility: PASSED")


def verify_invalid_input(device):
    model = create_model().to(
        device
    )

    invalid_features = torch.zeros(
        2,
        1,
        64,
        200,
        device=device,
    )

    try:
        model(invalid_features)

    except ValueError:
        print(
            "Invalid CNN Input Verification: PASSED"
        )

        return

    raise AssertionError(
        "Invalid CNN input was accepted."
    )


def main():
    start_time = time.perf_counter()

    set_seed(SEED)

    device = get_device()

    print("DeepTrace AI - Audio Model Verification")
    print("=" * 72)
    print(f"Device: {device}")
    print("Architecture: Log-Mel Spectrogram + 2D CNN")
    print("Storage: Memory-Mapped Audio Features")

    train_dataset = verify_dataset(
        "train"
    )

    verify_dataset("dev")
    verify_dataset("eval")

    features, labels, weights = (
        verify_dataloader(
            train_dataset
        )
    )

    verify_model(
        train_dataset,
        features,
        labels,
        weights,
        device,
    )

    verify_invalid_input(
        device
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    print("=" * 72)
    print(f"Total Verification Duration: {elapsed:.3f}s")
    print("Audio Model Verification: PASSED")


if __name__ == "__main__":
    main()