import hashlib
import time

import numpy as np
import torch

from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.audio.config import (
    BEST_MODEL_PATH,
    FEATURE_MANIFESTS,
    INPUT_CHANNELS,
    CONV_CHANNELS,
    POOL_OUTPUT_SIZE,
    CLASSIFIER_HIDDEN_SIZE,
    DROPOUT,
    N_MELS,
    SPECTROGRAM_FRAMES,
    BATCH_SIZE,
    NUM_WORKERS,
)

from ml.audio.dataset import DeepfakeAudioDataset
from ml.audio.model import create_model

from ml.audio.normalization import (
    AudioNormalizer,
    NORMALIZATION_PATH,
    get_feature_configuration,
)

from ml.audio.metrics import (
    aggregate_recording_predictions,
)

from ml.utils.device import get_device


ARCHITECTURE = "Log-Mel Spectrogram + 2D CNN"


def get_file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def get_model_configuration():
    return {
        "input_channels": INPUT_CHANNELS,
        "conv_channels": list(CONV_CHANNELS),
        "pool_output_size": list(POOL_OUTPUT_SIZE),
        "hidden_size": CLASSIFIER_HIDDEN_SIZE,
        "dropout": DROPOUT,
        "n_mels": N_MELS,
        "spectrogram_frames": SPECTROGRAM_FRAMES,
    }


def synchronize_device(device):
    if device.type == "mps":
        torch.mps.synchronize()

    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def load_audio_model(device=None):
    if device is None:
        device = get_device()

    if not BEST_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Audio checkpoint not found: {BEST_MODEL_PATH}"
        )

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["architecture"] != ARCHITECTURE:
        raise RuntimeError(
            "Audio checkpoint architecture mismatch."
        )

    if (
        checkpoint["model_configuration"]
        != get_model_configuration()
    ):
        raise RuntimeError(
            "Audio model configuration mismatch."
        )

    if (
        checkpoint["feature_configuration"]
        != get_feature_configuration()
    ):
        raise RuntimeError(
            "Audio feature configuration mismatch."
        )

    if checkpoint["recording_aggregation"] != "mean_segment_sigmoid":
        raise RuntimeError(
            "Recording aggregation mismatch."
        )

    normalization_hash = get_file_hash(
        NORMALIZATION_PATH
    )

    if (
        checkpoint["normalization_sha256"]
        != normalization_hash
    ):
        raise RuntimeError(
            "Audio normalization hash mismatch."
        )

    normalizer = AudioNormalizer()

    if (
        checkpoint["normalization_configuration"]
        != normalizer.configuration
    ):
        raise RuntimeError(
            "Embedded normalization configuration mismatch."
        )

    model = create_model()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device)
    model.eval()

    return {
        "model": model,
        "normalizer": normalizer,
        "checkpoint": checkpoint,
        "checkpoint_sha256": get_file_hash(
            BEST_MODEL_PATH
        ),
        "normalization_sha256": normalization_hash,
        "device": device,
    }


def verify_manifest_provenance(bundle, split):
    checkpoint = bundle["checkpoint"]

    training_hash = get_file_hash(
        FEATURE_MANIFESTS["train"]
    )

    if checkpoint["training_manifest_sha256"] != training_hash:
        raise RuntimeError(
            "Training feature manifest hash mismatch."
        )

    if split == "dev":
        development_hash = get_file_hash(
            FEATURE_MANIFESTS["dev"]
        )

        if (
            checkpoint["development_manifest_sha256"]
            != development_hash
        ):
            raise RuntimeError(
                "Development feature manifest hash mismatch."
            )


def predict_dataset(
    bundle,
    split,
    batch_size=BATCH_SIZE,
):
    if split not in ("train", "dev", "eval"):
        raise ValueError(
            f"Invalid prediction partition: {split}"
        )

    if batch_size < 1:
        raise ValueError(
            "Batch size must be positive."
        )

    verify_manifest_provenance(
        bundle,
        split,
    )

    model = bundle["model"]
    device = bundle["device"]

    dataset = DeepfakeAudioDataset(
        split,
        normalizer=bundle["normalizer"],
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    all_labels = []
    all_scores = []
    all_indices = []

    inference_seconds = 0.0

    start_time = time.perf_counter()

    model.eval()

    with torch.inference_mode():
        for features, labels, _, indices in tqdm(
            loader,
            desc=f"Predicting {split.upper()}",
        ):
            features = features.to(
                device,
                non_blocking=device.type == "cuda",
            )

            synchronize_device(device)

            batch_start = time.perf_counter()

            logits = model(features)

            scores = torch.sigmoid(logits)

            synchronize_device(device)

            inference_seconds += (
                time.perf_counter() - batch_start
            )

            all_labels.extend(
                labels.tolist()
            )

            all_scores.extend(
                scores.cpu().tolist()
            )

            all_indices.extend(
                indices.tolist()
            )

    (
        recording_labels,
        recording_scores,
        recording_predictions,
    ) = aggregate_recording_predictions(
        dataset.records,
        all_labels,
        all_scores,
        all_indices,
    )

    if len(recording_predictions) != dataset.get_recording_count():
        raise RuntimeError(
            "Recording prediction coverage mismatch."
        )

    segment_indices = np.asarray(
        all_indices,
        dtype=np.int64,
    )

    segment_scores = np.asarray(
        all_scores,
        dtype=np.float64,
    )

    order = np.argsort(
        segment_indices
    )

    segment_scores = segment_scores[order]

    elapsed = (
        time.perf_counter() - start_time
    )

    return {
        "split": split,
        "recording_labels": recording_labels,
        "recording_scores": recording_scores,
        "recording_predictions": recording_predictions,
        "segment_scores": segment_scores,
        "recording_count": len(recording_predictions),
        "segment_count": len(segment_scores),
        "inference_seconds": inference_seconds,
        "total_prediction_seconds": elapsed,
        "average_inference_ms_per_segment": (
            inference_seconds
            / len(segment_scores)
            * 1000
        ),
    }