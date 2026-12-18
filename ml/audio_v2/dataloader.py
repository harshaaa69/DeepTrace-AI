import torch

from torch.utils.data import DataLoader

from ml.audio_v2.config import SEED

from ml.audio_v2.augmented_dataset import AugmentedAudioV2Dataset

from ml.audio_v2.augmentation import AUGMENTATION_PROBABILITY

from ml.audio_v2.dataset import (
    DeepfakeAudioV2Dataset,
)


BATCH_SIZE = 32

NUM_WORKERS = 0


def create_audio_v2_loaders(
    fold_name,
    representation,
    device,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    seed=SEED,
    augmentation=False,
    augmentation_probability=AUGMENTATION_PROBABILITY,
):
    if batch_size <= 0:
        raise ValueError(
            "Batch size must be positive."
        )

    if num_workers < 0:
        raise ValueError(
            "Invalid DataLoader worker count."
        )

    if augmentation and num_workers != 0:
        raise ValueError(
            "Augmented training requires num_workers=0."
        )

    device = torch.device(device)

    if augmentation:
        training_dataset = AugmentedAudioV2Dataset(
            fold_name=fold_name,
            representation=representation,
            partition="train",
            augmentation_probability=augmentation_probability,
            seed=seed,
        )

    else:
        training_dataset = DeepfakeAudioV2Dataset(
            fold_name=fold_name,
            representation=representation,
            partition="train",
        )

    validation_dataset = DeepfakeAudioV2Dataset(
        fold_name=fold_name,
        representation=representation,
        partition="val",
    )

    generator = torch.Generator()

    generator.manual_seed(seed)

    pin_memory = (
        device.type == "cuda"
    )

    training_loader = DataLoader(
        training_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator,
        persistent_workers=num_workers > 0,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )

    return (
        training_loader,
        validation_loader,
        training_dataset,
        validation_dataset,
    )