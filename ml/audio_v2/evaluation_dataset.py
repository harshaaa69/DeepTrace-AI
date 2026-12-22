import csv
import hashlib
import json

import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

from ml.audio_v2.config import (
    ROOT,
    REPORT_DIR,
    LFCC_FEATURE_DIR,
    LFCC_COEFFICIENTS,
    SPECTROGRAM_FRAMES,
)

from ml.audio_v2.normalization import FoldAudioNormalizer


EXPECTED_RECORDINGS = 71237
EXPECTED_SEGMENTS = 91386
BATCH_SIZE = 32


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_evaluation_configuration():
    calibration_dir = REPORT_DIR / "calibration"

    threshold_path = (
        calibration_dir / "threshold_config.json"
    )

    threshold_verification_path = (
        calibration_dir / "threshold_verification.json"
    )

    integrity_path = (
        REPORT_DIR
        / "evaluation_feature_integrity_verification.json"
    )

    configuration = json.loads(
        threshold_path.read_text()
    )

    verification = json.loads(
        threshold_verification_path.read_text()
    )

    integrity = json.loads(
        integrity_path.read_text()
    )

    require(
        configuration["status"] == "completed"
        and configuration["threshold_frozen"]
        and not configuration["evaluation_partition_used"],
        "Invalid frozen threshold configuration.",
    )

    require(
        configuration["representation"] == "lfcc"
        and configuration["fold"] == "full"
        and configuration["experiment"] == "lfcc_standard",
        "Unexpected evaluation model configuration.",
    )

    require(
        configuration["decision_rule"]
        == "spoof_score >= threshold"
        and configuration["recording_aggregation"]
        == "mean_segment_sigmoid",
        "Unexpected decision or aggregation policy.",
    )

    require(
        0 < float(configuration["threshold"]) < 1,
        "Invalid decision threshold.",
    )

    require(
        verification["verification_status"] == "passed"
        and integrity["verification_status"] == "passed",
        "Required integrity verification is unavailable.",
    )

    require(
        integrity["partition"] == "eval"
        and integrity["recordings"] == EXPECTED_RECORDINGS
        and integrity["segments"] == EXPECTED_SEGMENTS,
        "Unexpected evaluation integrity configuration.",
    )

    require(
        integrity["threshold_frozen"]
        and not integrity["normalization_refitted"],
        "Invalid evaluation preprocessing provenance.",
    )

    threshold_hash = file_hash(threshold_path)

    require(
        threshold_hash
        == verification["threshold_config_sha256"]
        == integrity["threshold_config_sha256"],
        "Frozen threshold fingerprint mismatch.",
    )

    checkpoint_path = (
        ROOT / configuration["checkpoint_path"]
    )

    normalization_path = (
        ROOT / configuration["normalization_path"]
    )

    require(
        file_hash(checkpoint_path)
        == configuration["checkpoint_sha256"]
        == integrity["checkpoint_sha256"],
        "Checkpoint fingerprint mismatch.",
    )

    require(
        file_hash(normalization_path)
        == configuration["normalization_sha256"]
        == integrity["normalization_sha256"],
        "Normalization fingerprint mismatch.",
    )

    return configuration, integrity


class AudioV2EvaluationDataset(Dataset):
    def __init__(self):
        self.configuration, self.integrity = (
            load_evaluation_configuration()
        )

        self.feature_path = (
            LFCC_FEATURE_DIR / "eval/features.npy"
        )

        self.manifest_path = (
            LFCC_FEATURE_DIR / "eval/manifest.csv"
        )

        require(
            file_hash(self.manifest_path)
            == self.integrity["feature_manifest_sha256"],
            "Evaluation manifest fingerprint mismatch.",
        )

        with self.manifest_path.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as file:
            self.records = list(csv.DictReader(file))

        require(
            len(self.records) == EXPECTED_SEGMENTS,
            "Unexpected evaluation segment count.",
        )

        self.validate_records()

        fold_configuration = json.loads(
            (
                REPORT_DIR
                / "folds/full/fold_config.json"
            ).read_text()
        )

        self.normalizer = FoldAudioNormalizer(
            ROOT / self.configuration["normalization_path"],
            "lfcc",
            "full",
            fold_configuration["training_manifest"]["sha256"],
        )

        self._features = None

        self.verify_feature_array()

    def validate_records(self):
        expected_path = (
            self.feature_path.relative_to(ROOT).as_posix()
        )

        recording_ids = set()

        for index, record in enumerate(self.records):
            require(
                record["split"] == "eval",
                "Unexpected dataset partition.",
            )

            require(
                int(record["feature_index"]) == index,
                "Feature index mismatch.",
            )

            require(
                record["feature_path"] == expected_path,
                "Unexpected feature storage path.",
            )

            require(
                record["feature_type"] == "lfcc",
                "Unexpected feature representation.",
            )

            require(
                int(record["label"]) in (0, 1),
                "Invalid recording label.",
            )

            recording_ids.add(record["audio_id"])

        require(
            len(recording_ids) == EXPECTED_RECORDINGS,
            "Unexpected evaluation recording count.",
        )

    def verify_feature_array(self):
        features = np.load(
            self.feature_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        require(
            features.shape == (
                EXPECTED_SEGMENTS,
                LFCC_COEFFICIENTS,
                SPECTROGRAM_FRAMES,
            ),
            "Invalid evaluation feature shape.",
        )

        require(
            features.dtype == np.float32,
            "Invalid evaluation feature data type.",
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

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_features"] = None
        return state

    def __getitem__(self, index):
        if not 0 <= index < len(self.records):
            raise IndexError(index)

        record = self.records[index]

        features = self.open_features()[
            int(record["feature_index"])
        ]

        normalized, mask = self.normalizer.normalize(
            features,
            int(record["valid_samples"]),
        )

        feature_tensor = torch.from_numpy(
            normalized
        ).unsqueeze(0)

        mask_tensor = torch.from_numpy(mask)

        label_tensor = torch.tensor(
            int(record["label"]),
            dtype=torch.float32,
        )

        return (
            feature_tensor,
            mask_tensor,
            label_tensor,
            index,
        )

    def get_record_metadata(self, index):
        return self.records[index]

    def get_recording_count(self):
        return EXPECTED_RECORDINGS


def create_evaluation_loader(
    device,
    batch_size=BATCH_SIZE,
    num_workers=0,
):
    if batch_size <= 0:
        raise ValueError("Invalid batch size.")

    if num_workers < 0:
        raise ValueError("Invalid worker count.")

    device = torch.device(device)

    dataset = AudioV2EvaluationDataset()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        persistent_workers=num_workers > 0,
    )

    return loader, dataset