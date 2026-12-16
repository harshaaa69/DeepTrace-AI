import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from ml.image.config import (
    TRAIN_MANIFEST,
    LEARNING_RATE,
    WEIGHT_DECAY,
)

from ml.image.dataset import DeepfakeImageDataset
from ml.image.transforms import get_eval_transforms
from ml.image.model import create_model
from ml.utils.device import get_device


def main():
    print("DeepTrace AI - Image Model Verification")
    print("=" * 60)

    device = get_device()

    dataset = DeepfakeImageDataset(
        TRAIN_MANIFEST,
        get_eval_transforms(),
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
    )

    images, labels = next(iter(loader))

    images = images.to(device)
    labels = labels.to(device)

    print(f"Selected Device: {device}")
    print("Loading Pretrained EfficientNet-B0")

    model = create_model(
        pretrained=True
    ).to(device)

    classifier = model.backbone.classifier[-1]

    if not isinstance(classifier, nn.Linear):
        raise TypeError(
            "Expected an nn.Linear classification layer."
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

    print("Pretrained Weights: LOADED")
    print(f"Total Parameters: {total_parameters:,}")
    print(f"Trainable Parameters: {trainable_parameters:,}")

    model.eval()

    with torch.no_grad():
        logits = model(images)
        probabilities = torch.sigmoid(logits)
        features = model.extract_features(images)

    assert logits.shape == (4,)
    assert probabilities.shape == (4,)
    assert features.shape == (4, 1280)

    assert torch.isfinite(logits).all().item()
    assert torch.isfinite(features).all().item()

    assert torch.all(
        (probabilities >= 0)
        & (probabilities <= 1)
    ).item()

    print("-" * 60)
    print(f"Input Shape: {tuple(images.shape)}")
    print(f"Logit Shape: {tuple(logits.shape)}")
    print(f"Feature Shape: {tuple(features.shape)}")
    print(f"Probability Shape: {tuple(probabilities.shape)}")
    print("Forward Propagation: PASSED")
    print("Feature Extraction: PASSED")

    positive_weight = torch.tensor(
        [dataset.get_positive_weight()],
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

    model.train()

    optimizer.zero_grad(set_to_none=True)

    parameter_before = (
        classifier.weight.detach().clone()
    )

    logits = model(images)
    loss = criterion(logits, labels)

    assert torch.isfinite(loss).item()

    loss.backward()

    gradient = classifier.weight.grad

    if gradient is None:
        raise RuntimeError(
            "Classification layer gradient is missing."
        )

    assert torch.isfinite(gradient).all().item()

    optimizer.step()

    parameter_after = (
        classifier.weight.detach()
    )

    assert not torch.equal(
        parameter_before,
        parameter_after,
    )

    print("-" * 60)
    print(f"Positive Class Weight: {positive_weight.item()}")
    print(f"Training Loss: {loss.item():.6f}")
    print("Loss Computation: PASSED")
    print("Backpropagation: PASSED")
    print("Optimizer Update: PASSED")

    print("=" * 60)
    print("Image Model Verification: PASSED")


if __name__ == "__main__":
    main()