import hashlib

import numpy as np
import torch

from PIL import Image

from ml.image.model import create_model
from ml.image.transforms import get_eval_transforms

from ml.video.config import (
    IMAGE_MODEL_PATH,
    IMAGE_SIZE,
    FEATURE_DIM,
)

from ml.utils.device import get_device


class VideoSpatialEncoder:
    def __init__(self, device=None):
        self.device = (
            device
            if device is not None
            else get_device()
        )

        if not IMAGE_MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Image checkpoint not found: {IMAGE_MODEL_PATH}"
            )

        with IMAGE_MODEL_PATH.open("rb") as file:
            self.checkpoint_hash = hashlib.file_digest(
                file,
                "sha256",
            ).hexdigest()

        checkpoint = torch.load(
            IMAGE_MODEL_PATH,
            map_location="cpu",
            weights_only=True,
        )

        self.checkpoint_epoch = int(
            checkpoint["epoch"]
        )

        self.model = create_model(
            pretrained=False
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.requires_grad_(False)

        self.model = self.model.to(
            self.device
        )

        self.model.eval()

        self.transform = get_eval_transforms()

    def prepare_frames(self, frames):
        if not isinstance(frames, np.ndarray):
            raise TypeError(
                "Expected a NumPy frame sequence."
            )

        if frames.ndim != 4:
            raise ValueError(
                "Expected a four-dimensional frame sequence."
            )

        if frames.shape[1:] != (
            IMAGE_SIZE,
            IMAGE_SIZE,
            3,
        ):
            raise ValueError(
                f"Invalid frame dimensions: {frames.shape}"
            )

        if frames.dtype != np.uint8:
            raise ValueError(
                "Expected uint8 RGB frames."
            )

        if len(frames) == 0:
            raise ValueError(
                "Frame sequence is empty."
            )

        tensors = []

        for frame in frames:
            image = Image.fromarray(frame)

            transformed = self.transform(
                image
            )

            if not isinstance(
                transformed,
                torch.Tensor,
            ):
                raise TypeError(
                    "Expected a transformed PyTorch tensor."
                )

            tensors.append(
                transformed
            )

        return torch.stack(
            tensors,
            dim=0,
        )

    def encode(self, frames, batch_size=32):
        if batch_size < 1:
            raise ValueError(
                "Batch size must be positive."
            )

        frame_tensor = self.prepare_frames(
            frames
        )

        feature_batches = []
        score_batches = []

        self.model.eval()

        with torch.inference_mode():
            for start in range(
                0,
                len(frame_tensor),
                batch_size,
            ):
                batch = frame_tensor[
                    start:start + batch_size
                ].to(self.device)

                features = (
                    self.model.extract_features(batch)
                )

                logits = (
                    self.model.backbone.classifier(features)
                    .squeeze(1)
                )

                scores = torch.sigmoid(
                    logits
                )

                feature_batches.append(
                    features.cpu().numpy()
                )

                score_batches.append(
                    scores.cpu().numpy()
                )

        features = np.concatenate(
            feature_batches,
            axis=0,
        ).astype(
            np.float32,
            copy=False,
        )

        scores = np.concatenate(
            score_batches,
            axis=0,
        ).astype(
            np.float32,
            copy=False,
        )

        if features.shape != (
            len(frames),
            FEATURE_DIM,
        ):
            raise RuntimeError(
                f"Invalid feature shape: {features.shape}"
            )

        if scores.shape != (
            len(frames),
        ):
            raise RuntimeError(
                f"Invalid score shape: {scores.shape}"
            )

        if not np.isfinite(features).all():
            raise RuntimeError(
                "Non-finite spatial features detected."
            )

        if not np.isfinite(scores).all():
            raise RuntimeError(
                "Non-finite classification scores detected."
            )

        if np.any(scores < 0) or np.any(scores > 1):
            raise RuntimeError(
                "Classification scores are out of range."
            )

        return {
            "features": features,
            "frame_fake_scores": scores,
        }