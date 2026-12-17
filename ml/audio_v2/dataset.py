import csv
import json

from collections import Counter

import numpy as np
import torch

from torch.utils.data import Dataset

from ml.audio_v2.config import (
    ROOT,
    REPORT_DIR,
    ATTACKS,
    SPECTROGRAM_FRAMES,
    NUM_SAMPLES,
)

from ml.audio_v2.prepare_folds import FOLD_DIR

from ml.audio_v2.compute_normalization import (
    NORMALIZATION_DIR,
    FOLD_NAMES,
    REPRESENTATIONS,
)

from ml.audio_v2.normalization import (
    FEATURE_DIMENSIONS,
    FoldAudioNormalizer,
)

from ml.audio_v2.extract_features import get_file_hash


INTEGRITY_REPORT = (
    REPORT_DIR
    / "normalization_integrity_verification.json"
)

SOURCE_SEGMENT_COUNTS = {
    "train": 34036,
    "dev": 34047,
}

PATH_FIELDS = {
    "log_mel": "log_mel_feature_path",
    "lfcc": "lfcc_feature_path",
}


class DeepfakeAudioV2Dataset(Dataset):
    def __init__(
        self,
        fold_name,
        representation,
        partition,
    ):
        if fold_name not in FOLD_NAMES:
            raise ValueError(
                f"Unsupported fold: {fold_name}"
            )

        if representation not in REPRESENTATIONS:
            raise ValueError(
                f"Unsupported representation: {representation}"
            )

        if partition not in ("train", "val"):
            raise ValueError(
                f"Unsupported partition: {partition}"
            )

        self.fold_name = fold_name

        self.representation = representation

        self.partition = partition

        self.source_split = (
            "train"
            if partition == "train"
            else "dev"
        )

        self.feature_dimension = (
            FEATURE_DIMENSIONS[representation]
        )

        self.fold_configuration = (
            self.load_fold_configuration()
        )

        self.normalizer = (
            self.load_normalizer()
        )

        self.records = (
            self.load_records()
        )

        self.recording_metadata = {}

        self.recording_class_counts = Counter()

        self.segment_class_counts = Counter()

        self.validate_records()

        self.feature_path = (
            self.resolve_feature_path()
        )

        self._features = None

        self.verify_feature_array()

    def load_fold_configuration(self):
        path = (
            FOLD_DIR
            / self.fold_name
            / "fold_config.json"
        )

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            configuration = json.load(file)

        if configuration["fold"] != self.fold_name:
            raise RuntimeError(
                "Fold configuration mismatch."
            )

        if configuration["evaluation_partition_used"] is not False:
            raise RuntimeError(
                "Evaluation partition contamination."
            )

        return configuration

    def load_normalizer(self):
        with INTEGRITY_REPORT.open(
            "r",
            encoding="utf-8",
        ) as file:
            report = json.load(file)

        if report["verification_status"] != "passed":
            raise RuntimeError(
                "Normalization integrity verification failed."
            )

        if report["mode"] != "full":
            raise RuntimeError(
                "Full normalization verification required."
            )

        if report["verified_configurations"] != 14:
            raise RuntimeError(
                "Incomplete normalization verification."
            )

        if report["validation_used_for_fitting"] is not False:
            raise RuntimeError(
                "Validation normalization contamination."
            )

        if report["evaluation_partition_used"] is not False:
            raise RuntimeError(
                "Evaluation normalization contamination."
            )

        matching = [
            item
            for item in report["configurations"]
            if item["fold"] == self.fold_name
            and item["representation"] == self.representation
        ]

        if len(matching) != 1:
            raise RuntimeError(
                "Verified normalization configuration not found."
            )

        path = (
            NORMALIZATION_DIR
            / self.fold_name
            / f"{self.representation}.json"
        )

        if get_file_hash(path) != matching[0]["normalization_sha256"]:
            raise RuntimeError(
                "Normalization fingerprint mismatch."
            )

        training_hash = self.fold_configuration[
            "training_manifest"
        ]["sha256"]

        normalizer = FoldAudioNormalizer(
            configuration_path=path,
            representation=self.representation,
            fold_name=self.fold_name,
            training_manifest_sha256=training_hash,
        )

        if (
            normalizer.configuration["training_attacks"]
            != self.fold_configuration["separation"]["training_attacks"]
        ):
            raise RuntimeError(
                "Normalization attack configuration mismatch."
            )

        return normalizer

    def load_records(self):
        manifest_key = (
            "training_manifest"
            if self.partition == "train"
            else "validation_manifest"
        )

        manifest = self.fold_configuration[
            manifest_key
        ]

        path = ROOT / manifest["path"]

        if get_file_hash(path) != manifest["sha256"]:
            raise RuntimeError(
                "Dataset manifest fingerprint mismatch."
            )

        with path.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as file:
            records = list(
                csv.DictReader(file)
            )

        summary_key = (
            "training"
            if self.partition == "train"
            else "validation"
        )

        expected_count = self.fold_configuration[
            summary_key
        ]["segments"]

        if len(records) != expected_count:
            raise RuntimeError(
                "Dataset segment count mismatch."
            )

        if not records:
            raise RuntimeError(
                "Dataset contains no records."
            )

        return records

    def validate_records(self):
        feature_indices = set()

        segment_counts = Counter()

        segment_indices = {}

        attacks = set()

        for record in self.records:
            if record["split"] != self.source_split:
                raise RuntimeError(
                    "Incorrect source dataset partition."
                )

            feature_index = int(
                record["feature_index"]
            )

            if not 0 <= feature_index < SOURCE_SEGMENT_COUNTS[self.source_split]:
                raise RuntimeError(
                    "Feature index outside source array bounds."
                )

            if feature_index in feature_indices:
                raise RuntimeError(
                    "Duplicate feature index."
                )

            feature_indices.add(
                feature_index
            )

            label = int(record["label"])

            attack = record["attack_id"]

            if label not in (0, 1):
                raise RuntimeError(
                    "Invalid binary label."
                )

            if label == 0 and attack != "-":
                raise RuntimeError(
                    "Invalid bona fide attack identifier."
                )

            if label == 1:
                if attack not in ATTACKS:
                    raise RuntimeError(
                        "Invalid spoof attack identifier."
                    )

                attacks.add(attack)

            valid_samples = int(
                record["valid_samples"]
            )

            padded_samples = int(
                record["padded_samples"]
            )

            if not 0 < valid_samples <= NUM_SAMPLES:
                raise RuntimeError(
                    "Invalid valid sample count."
                )

            if padded_samples < 0:
                raise RuntimeError(
                    "Invalid padding count."
                )

            if valid_samples + padded_samples != NUM_SAMPLES:
                raise RuntimeError(
                    "Unexpected segment length."
                )

            audio_id = record["audio_id"]

            segment_counts[audio_id] += 1

            segment_index = int(
                record["segment_index"]
            )

            indices = segment_indices.setdefault(
                audio_id,
                set(),
            )

            if segment_index in indices:
                raise RuntimeError(
                    "Duplicate recording segment index."
                )

            indices.add(segment_index)

            self.segment_class_counts[label] += 1

            if audio_id not in self.recording_metadata:
                self.recording_metadata[
                    audio_id
                ] = record

                self.recording_class_counts[
                    label
                ] += 1

            else:
                original = (
                    self.recording_metadata[audio_id]
                )

                for field in (
                    "label",
                    "speaker_id",
                    "attack_id",
                    "audio_sha256",
                    "audio_path",
                ):
                    if record[field] != original[field]:
                        raise RuntimeError(
                            "Inconsistent recording metadata."
                        )

        attack_key = (
            "training_attacks"
            if self.partition == "train"
            else "validation_attacks"
        )

        expected_attacks = set(
            self.fold_configuration[
                "separation"
            ][attack_key]
        )

        if attacks != expected_attacks:
            raise RuntimeError(
                "Dataset attack configuration mismatch."
            )

        for record in self.records:
            audio_id = record["audio_id"]

            count = segment_counts[
                audio_id
            ]

            expected_count = int(
                record["recording_segment_count"]
            )

            if count != expected_count:
                raise RuntimeError(
                    "Incomplete recording segment coverage."
                )

            if segment_indices[audio_id] != set(range(count)):
                raise RuntimeError(
                    "Invalid recording segment sequence."
                )

            weight = float(
                record["recording_weight"]
            )

            if not np.isclose(
                weight,
                1.0 / count,
                rtol=0,
                atol=1e-8,
            ):
                raise RuntimeError(
                    "Invalid recording weight."
                )

        summary_key = (
            "training"
            if self.partition == "train"
            else "validation"
        )

        summary = self.fold_configuration[
            summary_key
        ]

        expected_recording_counts = {
            0: summary["bonafide_recordings"],
            1: summary["spoof_recordings"],
        }

        expected_segment_counts = {
            0: summary["bonafide_segments"],
            1: summary["spoof_segments"],
        }

        if dict(self.recording_class_counts) != expected_recording_counts:
            raise RuntimeError(
                "Recording class count mismatch."
            )

        if dict(self.segment_class_counts) != expected_segment_counts:
            raise RuntimeError(
                "Segment class count mismatch."
            )

    def resolve_feature_path(self):
        field = PATH_FIELDS[
            self.representation
        ]

        paths = {
            record[field]
            for record in self.records
        }

        if len(paths) != 1:
            raise RuntimeError(
                "Expected a single source feature array."
            )

        path = ROOT / paths.pop()

        if not path.is_file():
            raise FileNotFoundError(
                f"Feature array not found: {path}"
            )

        return path

    def verify_feature_array(self):
        features = np.load(
            self.feature_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        expected_shape = (
            SOURCE_SEGMENT_COUNTS[self.source_split],
            self.feature_dimension,
            SPECTROGRAM_FRAMES,
        )

        if features.shape != expected_shape:
            raise RuntimeError(
                "Unexpected source feature dimensions."
            )

        if features.dtype != np.float32:
            raise RuntimeError(
                "Unexpected feature data type."
            )

        del features

    def open_features(self):
        if self._features is None:
            self._features = np.load(
                self.feature_path,
                mmap_mode="r",
                allow_pickle=False,
            )

        return self._features

    def __getstate__(self):
        state = self.__dict__.copy()

        state["_features"] = None

        return state

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        index = int(index)

        if not 0 <= index < len(self.records):
            raise IndexError(
                "Dataset index outside bounds."
            )

        record = self.records[index]

        feature_index = int(
            record["feature_index"]
        )

        features = self.open_features()[
            feature_index
        ]

        normalized, mask = self.normalizer.normalize(
            features,
            int(record["valid_samples"]),
        )

        feature_tensor = torch.from_numpy(
            normalized
        ).unsqueeze(0)

        mask_tensor = torch.from_numpy(
            mask
        )

        label_tensor = torch.tensor(
            float(record["label"]),
            dtype=torch.float32,
        )

        weight_tensor = torch.tensor(
            float(record["recording_weight"]),
            dtype=torch.float32,
        )

        return (
            feature_tensor,
            mask_tensor,
            label_tensor,
            weight_tensor,
            index,
        )

    def get_recording_count(self):
        return len(
            self.recording_metadata
        )

    def get_recording_class_counts(self):
        return dict(
            self.recording_class_counts
        )

    def get_segment_class_counts(self):
        return dict(
            self.segment_class_counts
        )

    def get_positive_weight(self):
        negative = self.recording_class_counts[0]

        positive = self.recording_class_counts[1]

        if positive <= 0:
            raise RuntimeError(
                "No spoof recordings available."
            )

        return negative / positive

    def get_record_metadata(self, index):
        return self.records[int(index)]