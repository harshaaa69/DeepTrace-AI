import csv

from collections import Counter

import numpy as np
import torch

from torch.utils.data import Dataset

from ml.audio.config import (
    ROOT,
    FEATURE_DIR,
    FEATURE_MANIFESTS,
    N_MELS,
    SPECTROGRAM_FRAMES,
    NUM_SAMPLES,
)

from ml.audio.normalization import AudioNormalizer


class DeepfakeAudioDataset(Dataset):
    def __init__(self, split, normalizer=None):
        if split not in ("train", "dev", "eval"):
            raise ValueError(
                f"Invalid dataset split: {split}"
            )

        self.split = split

        self.normalizer = (
            normalizer
            if normalizer is not None
            else AudioNormalizer()
        )

        self.manifest_path = FEATURE_MANIFESTS[split]

        self.feature_path = (
            FEATURE_DIR
            / split
            / "spectrograms.npy"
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
                "Audio feature manifest is empty."
            )

        self.array = None

        self.recording_counts = Counter(
            record["audio_id"]
            for record in self.records
        )

        self.recording_labels = {}

        self.verify_metadata()
        self.verify_array()

    def verify_metadata(self):
        relative_feature_path = (
            self.feature_path.relative_to(ROOT)
            .as_posix()
        )

        for index, record in enumerate(self.records):
            if record["split"] != self.split:
                raise RuntimeError(
                    "Dataset split mismatch."
                )

            if record["feature_path"] != relative_feature_path:
                raise RuntimeError(
                    "Feature path mismatch."
                )

            if int(record["feature_index"]) != index:
                raise RuntimeError(
                    "Feature index mismatch."
                )

            label = int(record["label"])

            if label not in (0, 1):
                raise ValueError(
                    "Invalid audio class label."
                )

            audio_id = record["audio_id"]

            if audio_id in self.recording_labels:
                if self.recording_labels[audio_id] != label:
                    raise RuntimeError(
                        "Inconsistent recording labels."
                    )

            else:
                self.recording_labels[audio_id] = label

            valid_samples = int(
                record["valid_samples"]
            )

            if not 0 < valid_samples <= NUM_SAMPLES:
                raise ValueError(
                    "Invalid valid sample count."
                )

            segment_count = self.recording_counts[
                audio_id
            ]

            if int(record["recording_segment_count"]) != segment_count:
                raise RuntimeError(
                    "Recording segment count mismatch."
                )

            expected_weight = 1.0 / segment_count

            actual_weight = float(
                record["recording_weight"]
            )

            if not np.isclose(
                actual_weight,
                expected_weight,
                rtol=0,
                atol=1e-8,
            ):
                raise RuntimeError(
                    "Invalid recording weight."
                )

    def verify_array(self):
        array = np.load(
            self.feature_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        expected_shape = (
            len(self.records),
            N_MELS,
            SPECTROGRAM_FRAMES,
        )

        if array.shape != expected_shape:
            raise RuntimeError(
                "Audio feature array shape mismatch."
            )

        if array.dtype != np.float32:
            raise RuntimeError(
                "Audio feature data type mismatch."
            )

        del array

    def get_array(self):
        if self.array is None:
            self.array = np.load(
                self.feature_path,
                mmap_mode="r",
                allow_pickle=False,
            )

        return self.array

    def __getstate__(self):
        state = self.__dict__.copy()
        state["array"] = None

        return state

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        array = self.get_array()

        feature = array[
            int(record["feature_index"])
        ]

        normalized = self.normalizer.normalize(
            feature,
            int(record["valid_samples"]),
        )

        features = torch.from_numpy(
            normalized
        ).unsqueeze(0)

        label = torch.tensor(
            int(record["label"]),
            dtype=torch.float32,
        )

        recording_weight = torch.tensor(
            float(record["recording_weight"]),
            dtype=torch.float32,
        )

        return (
            features,
            label,
            recording_weight,
            index,
        )

    def get_recording_class_counts(self):
        return Counter(
            self.recording_labels.values()
        )

    def get_segment_class_counts(self):
        return Counter(
            int(record["label"])
            for record in self.records
        )

    def get_positive_weight(self):
        counts = self.get_recording_class_counts()

        negative = counts.get(0, 0)
        positive = counts.get(1, 0)

        if negative == 0 or positive == 0:
            raise RuntimeError(
                "Both audio classes must be present."
            )

        return negative / positive

    def get_recording_count(self):
        return len(self.recording_labels)

    def get_record_metadata(self, index):
        return dict(
            self.records[index]
        )