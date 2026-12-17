import torch

from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from ml.video.config import (
    BATCH_SIZE,
    NUM_WORKERS,
    SEQUENCE_LENGTH,
    FEATURE_DIM,
    HIDDEN_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    SEED,
)

from ml.video.dataset import DeepfakeVideoDataset
from ml.video.model import create_model

from ml.utils.device import get_device
from ml.utils.seed import set_seed


def main():
    print("DeepTrace AI - Video Model Verification")
    print("=" * 72)

    set_seed(SEED)

    device = get_device()

    train_dataset = DeepfakeVideoDataset(
        "train"
    )

    val_dataset = DeepfakeVideoDataset(
        "val"
    )

    test_dataset = DeepfakeVideoDataset(
        "test"
    )

    checkpoint_hashes = {
        train_dataset.encoder_checkpoint_hash,
        val_dataset.encoder_checkpoint_hash,
        test_dataset.encoder_checkpoint_hash,
    }

    if len(checkpoint_hashes) != 1:
        raise RuntimeError(
            "Spatial encoder checkpoint mismatch."
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
    )

    features, labels = next(
        iter(train_loader)
    )

    features = features.to(device)
    labels = labels.to(device)

    print(f"Device: {device}")
    print(f"Training Videos: {len(train_dataset)}")
    print(f"Validation Videos: {len(val_dataset)}")
    print(f"Testing Videos: {len(test_dataset)}")
    print(f"Training Classes: {train_dataset.get_class_counts()}")
    print(f"Positive Class Weight: {train_dataset.get_positive_weight()}")

    print("-" * 72)
    print("Video DataLoader Verification")

    assert features.shape == (
        BATCH_SIZE,
        SEQUENCE_LENGTH,
        FEATURE_DIM,
    )

    assert labels.shape == (
        BATCH_SIZE,
    )

    assert features.dtype == torch.float32
    assert labels.dtype == torch.float32

    assert torch.isfinite(
        features
    ).all().item()

    print(f"Feature Batch Shape: {tuple(features.shape)}")
    print(f"Label Batch Shape: {tuple(labels.shape)}")
    print(f"Feature Data Type: {features.dtype}")
    print(f"Tensor Device: {features.device}")
    print("Video DataLoader: PASSED")

    print("-" * 72)
    print("BiLSTM Model Verification")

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

    print(f"Total Parameters: {total_parameters:,}")
    print(f"Trainable Parameters: {trainable_parameters:,}")

    model.eval()

    with torch.no_grad():
        logits = model(features)

        probabilities = torch.sigmoid(
            logits
        )

        temporal_features = (
            model.extract_temporal_features(
                features
            )
        )

    assert logits.shape == (
        BATCH_SIZE,
    )

    assert probabilities.shape == (
        BATCH_SIZE,
    )

    assert temporal_features.shape == (
        BATCH_SIZE,
        HIDDEN_SIZE * 2,
    )

    assert torch.isfinite(
        logits
    ).all().item()

    assert torch.isfinite(
        temporal_features
    ).all().item()

    assert torch.all(
        (probabilities >= 0)
        & (probabilities <= 1)
    ).item()

    print(f"Input Shape: {tuple(features.shape)}")
    print(f"Temporal Feature Shape: {tuple(temporal_features.shape)}")
    print(f"Logit Shape: {tuple(logits.shape)}")
    print(f"Probability Shape: {tuple(probabilities.shape)}")
    print("Forward Propagation: PASSED")
    print("Temporal Feature Extraction: PASSED")

    positive_weight = torch.tensor(
        [train_dataset.get_positive_weight()],
        dtype=torch.float32,
        device=device,
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=positive_weight
    )

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    classifier = model.classifier[-1]

    if not isinstance(classifier, nn.Linear):
        raise TypeError(
            "Invalid classification layer."
        )

    model.train()

    optimizer.zero_grad(
        set_to_none=True
    )

    parameter_before = (
        classifier.weight.detach().clone()
    )

    logits = model(features)

    loss = criterion(
        logits,
        labels,
    )

    assert torch.isfinite(
        loss
    ).item()

    loss.backward()

    gradient = classifier.weight.grad

    if gradient is None:
        raise RuntimeError(
            "Missing classification gradient."
        )

    assert torch.isfinite(
        gradient
    ).all().item()

    recurrent_gradient = None

    for parameter in model.temporal_encoder.parameters():
        if parameter.grad is not None:
            recurrent_gradient = parameter.grad
            break

    if recurrent_gradient is None:
        raise RuntimeError(
            "Missing BiLSTM gradient."
        )

    assert torch.isfinite(
        recurrent_gradient
    ).all().item()

    optimizer.step()

    parameter_after = (
        classifier.weight.detach()
    )

    assert not torch.equal(
        parameter_before,
        parameter_after,
    )

    print("-" * 72)
    print(f"Training Loss: {loss.item():.6f}")
    print("Loss Computation: PASSED")
    print("Classification Backpropagation: PASSED")
    print("BiLSTM Backpropagation: PASSED")
    print("Optimizer Update: PASSED")

    print("=" * 72)
    print("Video Model Verification: PASSED")


if __name__ == "__main__":
    main()