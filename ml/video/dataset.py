import csv
from collections import Counter

import numpy as np
import torch

from torch.utils.data import Dataset

from ml.video.config import (
    ROOT,
    MANIFEST_DIR,
    SEQUENCE_LENGTH,
    FEATURE_DIM,
)


class DeepfakeVideoDataset(Dataset):
    def __init__(self, split):
        if split not in ("train", "val", "test"):
            raise ValueError(
                f"Invalid dataset split: {split}"
            )

        self.split = split

        self.manifest_path = (
            MANIFEST_DIR / f"video_features_{split}.csv"
        )

        with self.manifest_path.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as file:
            self.records = list(
                csv.DictReader(file)
            )

        if not self.records:
            raise RuntimeError(
                f"Empty video dataset: {split}"
            )

        self.checkpoint_hashes = {
            record["encoder_checkpoint_sha256"]
            for record in self.records
        }

        if len(self.checkpoint_hashes) != 1:
            raise RuntimeError(
                "Inconsistent spatial encoder checkpoints."
            )

        self.encoder_checkpoint_hash = next(
            iter(self.checkpoint_hashes)
        )

        for record in self.records:
            if record["split"] != self.split:
                raise ValueError(
                    "Dataset split mismatch."
                )

            if int(record["label"]) not in (0, 1):
                raise ValueError(
                    "Invalid binary classification label."
                )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        feature_path = ROOT / record["path"]

        with np.load(
            feature_path,
            allow_pickle=False,
        ) as data:
            features = np.asarray(
                data["features"],
                dtype=np.float32,
            )

        if features.shape != (
            SEQUENCE_LENGTH,
            FEATURE_DIM,
        ):
            raise RuntimeError(
                f"Invalid feature shape: {features.shape}"
            )

        if not np.isfinite(features).all():
            raise RuntimeError(
                "Non-finite spatial features detected."
            )

        label = int(
            record["label"]
        )

        return (
            torch.from_numpy(features),
            torch.tensor(
                label,
                dtype=torch.float32,
            ),
        )

    def get_class_counts(self):
        return Counter(
            int(record["label"])
            for record in self.records
        )

    def get_positive_weight(self):
        counts = self.get_class_counts()

        real_count = counts[0]
        fake_count = counts[1]

        if real_count == 0 or fake_count == 0:
            raise RuntimeError(
                "Both classes must be present."
            )

        return real_count / fake_count