from torch.utils.data import DataLoader

from ml.image.config import (
    BATCH_SIZE,
    NUM_WORKERS,
    TRAIN_MANIFEST,
    VAL_MANIFEST,
    TEST_MANIFEST,
)

from ml.image.dataset import DeepfakeImageDataset

from ml.image.transforms import (
    get_train_transforms,
    get_eval_transforms,
)

from ml.utils.device import get_device


def main():
    print("DeepTrace AI - Image DataLoader Verification")
    print("=" * 60)

    device = get_device()

    train_dataset = DeepfakeImageDataset(
        TRAIN_MANIFEST,
        get_train_transforms(),
    )

    val_dataset = DeepfakeImageDataset(
        VAL_MANIFEST,
        get_eval_transforms(),
    )

    test_dataset = DeepfakeImageDataset(
        TEST_MANIFEST,
        get_eval_transforms(),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
    )

    images, labels = next(iter(train_loader))

    images = images.to(device)
    labels = labels.to(device)

    print(f"Selected Device: {device}")
    print(f"Training Images: {len(train_dataset)}")
    print(f"Validation Images: {len(val_dataset)}")
    print(f"Testing Images: {len(test_dataset)}")
    print(f"Training Classes: {train_dataset.get_class_counts()}")
    print(f"Positive Class Weight: {train_dataset.get_positive_weight()}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Image Batch Shape: {tuple(images.shape)}")
    print(f"Label Batch Shape: {tuple(labels.shape)}")
    print(f"Image Data Type: {images.dtype}")
    print(f"Label Data Type: {labels.dtype}")
    print(f"Tensor Device: {images.device}")

    assert tuple(images.shape) == (
        BATCH_SIZE, 3, 224, 224
    )

    assert tuple(labels.shape) == (
        BATCH_SIZE,
    )

    print("=" * 60)
    print("Image DataLoader Verification: PASSED")


if __name__ == "__main__":
    main()