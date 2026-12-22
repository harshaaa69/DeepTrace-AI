import hashlib
import json
import math

from pathlib import Path

import torch

from ml.audio_v2.config import MODEL_DIR, REPORT_DIR

from ml.audio_v2.model import (
    create_model,
    get_model_configuration,
)

from ml.audio_v2.normalization import FoldAudioNormalizer

from ml.utils.device import get_device


DEFAULT_CHECKPOINT = (
    MODEL_DIR / "full/lfcc_standard/best_model.pth"
)

DEFAULT_NORMALIZATION = (
    REPORT_DIR / "normalization/full/lfcc.json"
)

DEFAULT_THRESHOLD = (
    REPORT_DIR / "calibration/threshold_config.json"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def resolve_device(device):
    if device == "auto":
        return torch.device(get_device())

    if device not in ("cpu", "mps", "cuda"):
        raise ValueError(
            f"Unsupported device: {device}"
        )

    if device == "mps":
        require(
            torch.backends.mps.is_available(),
            "Apple MPS is unavailable.",
        )

    if device == "cuda":
        require(
            torch.cuda.is_available(),
            "CUDA is unavailable.",
        )

    return torch.device(device)


class ProductionAudioModel:
    def __init__(
        self,
        checkpoint_path=DEFAULT_CHECKPOINT,
        normalization_path=DEFAULT_NORMALIZATION,
        threshold_path=DEFAULT_THRESHOLD,
        device="auto",
    ):
        self.checkpoint_path = Path(
            checkpoint_path
        ).expanduser().resolve()

        self.normalization_path = Path(
            normalization_path
        ).expanduser().resolve()

        self.threshold_path = Path(
            threshold_path
        ).expanduser().resolve()

        self.device = resolve_device(device)

        self.validate_artifact_paths()

        self.threshold_configuration = json.loads(
            self.threshold_path.read_text()
        )

        self.normalization_configuration = json.loads(
            self.normalization_path.read_text()
        )

        self.validate_threshold_configuration()

        self.artifact_hashes = {
            "checkpoint_sha256": file_hash(
                self.checkpoint_path
            ),
            "normalization_sha256": file_hash(
                self.normalization_path
            ),
            "threshold_config_sha256": file_hash(
                self.threshold_path
            ),
        }

        self.validate_artifact_hashes()

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        configuration = checkpoint["configuration"]

        self.validate_checkpoint(
            checkpoint,
            configuration,
        )

        training_manifest_sha256 = configuration[
            "fold_configuration"
        ]["training_manifest"]["sha256"]

        self.normalizer = FoldAudioNormalizer(
            self.normalization_path,
            "lfcc",
            "full",
            training_manifest_sha256,
        )

        require(
            self.normalizer.configuration
            == self.normalization_configuration,
            "Normalization configuration mismatch.",
        )

        self.model = create_model("lfcc")

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        for name, tensor in self.model.state_dict().items():
            require(
                torch.isfinite(tensor).all().item(),
                f"Invalid model tensor: {name}",
            )

        self.model_parameters = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

        require(
            self.model_parameters
            == self.threshold_configuration["model_parameters"],
            "Model parameter count mismatch.",
        )

        self.model.requires_grad_(False)
        self.model.to(self.device)
        self.model.eval()

        self.best_epoch = int(checkpoint["epoch"])

        self.threshold = float(
            self.threshold_configuration["threshold"]
        )

        self.architecture = "Masked Residual CNN"
        self.representation = "lfcc"

    def validate_artifact_paths(self):
        for path in (
            self.checkpoint_path,
            self.normalization_path,
            self.threshold_path,
        ):
            require(
                path.is_file(),
                f"Required model artifact is missing: {path}",
            )

            require(
                path.stat().st_size > 0,
                f"Model artifact is empty: {path}",
            )

    def validate_threshold_configuration(self):
        configuration = self.threshold_configuration

        expected = {
            "model_version": "audio_v2",
            "architecture": "Masked Residual CNN",
            "representation": "lfcc",
            "experiment": "lfcc_standard",
            "fold": "full",
            "threshold_policy": "development_fpr_constrained",
            "calibration_partition": "dev",
            "recording_aggregation": "mean_segment_sigmoid",
            "decision_rule": "spoof_score >= threshold",
            "threshold_frozen": True,
            "evaluation_partition_used": False,
            "status": "completed",
        }

        for key, value in expected.items():
            require(
                configuration.get(key) == value,
                f"Invalid threshold configuration: {key}",
            )

        threshold = float(configuration["threshold"])

        require(
            math.isfinite(threshold)
            and 0 < threshold < 1,
            "Invalid classification threshold.",
        )

    def validate_artifact_hashes(self):
        require(
            self.artifact_hashes["threshold_config_sha256"]
            == "1c1e4c91fb8220be24d07766687164c396bab3ee5f00b75facd5fe6a83ad1452",
            "Frozen threshold configuration fingerprint mismatch.",
        )

        for key in (
            "checkpoint_sha256",
            "normalization_sha256",
        ):
            require(
                self.artifact_hashes[key]
                == self.threshold_configuration[key],
                f"Artifact fingerprint mismatch: {key}",
            )

    def validate_checkpoint(
        self,
        checkpoint,
        configuration,
    ):
        expected = {
            "fold": "full",
            "representation": "lfcc",
            "experiment": "lfcc_standard",
            "augmentation_enabled": False,
            "evaluation_partition_used": False,
            "recording_aggregation": "mean_segment_sigmoid",
        }

        for key, value in expected.items():
            require(
                configuration.get(key) == value,
                f"Invalid checkpoint configuration: {key}",
            )

        require(
            not checkpoint["smoke"],
            "Smoke-test checkpoints cannot be deployed.",
        )

        require(
            checkpoint["epoch"]
            == self.threshold_configuration["best_epoch"],
            "Checkpoint epoch mismatch.",
        )

        require(
            configuration["model_configuration"]
            == get_model_configuration("lfcc"),
            "Model architecture configuration mismatch.",
        )

        require(
            configuration["normalization_configuration"]
            == self.normalization_configuration,
            "Embedded normalization mismatch.",
        )

    def get_metadata(self):
        return {
            "model_version": "audio_v2",
            "architecture": self.architecture,
            "representation": self.representation,
            "model_parameters": self.model_parameters,
            "best_epoch": self.best_epoch,
            "device": str(self.device),
            "threshold": self.threshold,
            "threshold_policy": (
                self.threshold_configuration[
                    "threshold_policy"
                ]
            ),
            "recording_aggregation": "mean_segment_sigmoid",
            "threshold_frozen": True,
            "normalization_refitted": False,
            "dataset_required": False,
            "model_training_mode": self.model.training,
            "artifact_hashes": dict(self.artifact_hashes),
        }