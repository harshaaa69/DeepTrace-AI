import csv
from collections import Counter

import torch
from PIL import Image
from torch.utils.data import Dataset

from ml.image.config import ROOT


class DeepfakeImageDataset(Dataset):
    def __init__(self, manifest_path, transform=None):
        self.manifest_path = manifest_path
        self.transform = transform

        with self.manifest_path.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as file:
            self.records = list(csv.DictReader(file))

        if not self.records:
            raise RuntimeError(
                f"Empty dataset: {self.manifest_path}"
            )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        image_path = ROOT / record["path"]
        label = int(record["label"])

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, torch.tensor(
            label,
            dtype=torch.float32,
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