import time

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm

from ml.audio_v2.config import ROOT

from ml.audio_v2.model import (
    create_model,
    get_model_configuration,
)

from ml.audio_v2.evaluation_dataset import (
    create_evaluation_loader,
    load_evaluation_configuration,
    require,
)

from ml.utils.device import get_device


def resolve_device(device="auto"):
    if device == "auto":
        return torch.device(get_device())

    if device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable.")

    elif device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")

    elif device != "cpu":
        raise ValueError(f"Unsupported device: {device}")

    return torch.device(device)


def load_frozen_model(device="auto"):
    device = resolve_device(device)

    configuration, integrity = (
        load_evaluation_configuration()
    )

    checkpoint_path = (
        ROOT / configuration["checkpoint_path"]
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    training_configuration = checkpoint["configuration"]

    require(
        not checkpoint["smoke"],
        "Smoke checkpoint cannot be evaluated.",
    )

    require(
        checkpoint["epoch"] == configuration["best_epoch"],
        "Checkpoint epoch mismatch.",
    )

    require(
        training_configuration["fold"] == "full"
        and training_configuration["representation"] == "lfcc"
        and training_configuration["experiment"] == "lfcc_standard",
        "Checkpoint configuration mismatch.",
    )

    require(
        not training_configuration["augmentation_enabled"]
        and not training_configuration["evaluation_partition_used"],
        "Invalid training provenance.",
    )

    require(
        training_configuration["model_configuration"]
        == get_model_configuration("lfcc"),
        "Model architecture configuration mismatch.",
    )

    model = create_model("lfcc")

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    require(
        parameter_count == configuration["model_parameters"],
        "Model parameter count mismatch.",
    )

    for parameter in model.parameters():
        require(
            torch.isfinite(parameter).all().item(),
            "Non-finite model parameters.",
        )

    model.requires_grad_(False)

    model = model.to(device)

    model.eval()

    return {
        "model": model,
        "device": device,
        "configuration": configuration,
        "integrity": integrity,
        "training_configuration": training_configuration,
        "parameter_count": parameter_count,
    }


def aggregate_recordings(segment_predictions, threshold):
    grouped = segment_predictions.groupby(
        "audio_id",
        sort=False,
    )

    for field in (
        "speaker_id",
        "attack_id",
        "label",
        "recording_segment_count",
    ):
        require(
            grouped[field].nunique().eq(1).all(),
            f"Inconsistent recording metadata: {field}",
        )

    recordings = grouped.agg(
        speaker_id=("speaker_id", "first"),
        attack_id=("attack_id", "first"),
        label=("label", "first"),
        spoof_score=("spoof_score", "mean"),
        segment_count=("segment_index", "count"),
        expected_segment_count=(
            "recording_segment_count",
            "first",
        ),
        minimum_segment_score=("spoof_score", "min"),
        maximum_segment_score=("spoof_score", "max"),
    ).reset_index()

    require(
        recordings["segment_count"].eq(
            recordings["expected_segment_count"]
        ).all(),
        "Incomplete recording aggregation.",
    )

    recordings["spoof_score"] = (
        recordings["spoof_score"].astype(np.float64)
    )

    recordings["prediction"] = (
        recordings["spoof_score"].to_numpy(
            dtype=np.float64
        ) >= float(threshold)
    ).astype(np.int64)

    recordings["predicted_class"] = np.where(
        recordings["prediction"] == 1,
        "spoof",
        "bonafide",
    )

    recordings["correct"] = (
        recordings["prediction"] == recordings["label"]
    )

    return recordings


@torch.inference_mode()
def predict_evaluation(
    bundle,
    batch_size=32,
    num_workers=0,
):
    started = time.perf_counter()

    model = bundle["model"]
    device = bundle["device"]

    configuration = bundle["configuration"]

    threshold = float(configuration["threshold"])

    loader, dataset = create_evaluation_loader(
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    require(
        dataset.configuration == configuration,
        "Inference configuration mismatch.",
    )

    require(
        dataset.normalizer.configuration
        == bundle["training_configuration"][
            "normalization_configuration"
        ],
        "Checkpoint normalization mismatch.",
    )

    require(
        not model.training,
        "Model must be in evaluation mode.",
    )

    segment_scores = np.full(
        len(dataset),
        np.nan,
        dtype=np.float64,
    )

    segment_labels = np.full(
        len(dataset),
        -1,
        dtype=np.int64,
    )

    processed = np.zeros(
        len(dataset),
        dtype=np.bool_,
    )

    inference_started = time.perf_counter()

    for features, masks, labels, indices in tqdm(
        loader,
        desc="Audio V2 evaluation inference",
    ):
        features = features.to(device)
        masks = masks.to(device)

        logits = model(features, masks)

        require(
            logits.shape == labels.shape,
            "Unexpected model output shape.",
        )

        probabilities = torch.sigmoid(logits)

        scores = (
            probabilities
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        batch_indices = indices.numpy()

        batch_labels = (
            labels.numpy().astype(np.int64)
        )

        require(
            np.isfinite(scores).all(),
            "Non-finite prediction scores.",
        )

        require(
            np.all((scores >= 0) & (scores <= 1)),
            "Prediction score outside valid range.",
        )

        require(
            not processed[batch_indices].any(),
            "Duplicate segment prediction.",
        )

        segment_scores[batch_indices] = scores

        segment_labels[batch_indices] = batch_labels

        processed[batch_indices] = True

    inference_duration = (
        time.perf_counter() - inference_started
    )

    require(
        processed.all(),
        "Incomplete evaluation inference.",
    )

    require(
        np.isfinite(segment_scores).all(),
        "Missing evaluation scores.",
    )

    rows = []

    for index, record in enumerate(dataset.records):
        label = int(record["label"])

        require(
            segment_labels[index] == label,
            "Prediction label alignment mismatch.",
        )

        rows.append(
            {
                "feature_index": index,
                "audio_id": record["audio_id"],
                "speaker_id": record["speaker_id"],
                "attack_id": record["attack_id"],
                "label": label,
                "segment_index": int(
                    record["segment_index"]
                ),
                "recording_segment_count": int(
                    record["recording_segment_count"]
                ),
                "start_seconds": float(
                    record["start_seconds"]
                ),
                "end_seconds": float(
                    record["end_seconds"]
                ),
                "valid_samples": int(
                    record["valid_samples"]
                ),
                "spoof_score": float(
                    segment_scores[index]
                ),
            }
        )

    segment_predictions = pd.DataFrame(rows)

    recording_predictions = aggregate_recordings(
        segment_predictions,
        threshold,
    )

    require(
        len(recording_predictions)
        == dataset.get_recording_count(),
        "Incomplete recording predictions.",
    )

    require(
        int(recording_predictions["segment_count"].sum())
        == len(dataset),
        "Recording segment coverage mismatch.",
    )

    require(
        recording_predictions["audio_id"].is_unique,
        "Duplicate recording predictions.",
    )

    require(
        recording_predictions["label"].value_counts().to_dict()
        == {0: 7355, 1: 63882},
        "Evaluation recording distribution mismatch.",
    )

    return {
        "recording_predictions": recording_predictions,
        "segment_predictions": segment_predictions,
        "recordings": len(recording_predictions),
        "segments": len(segment_predictions),
        "threshold": threshold,
        "device": str(device),
        "batch_size": batch_size,
        "inference_duration_seconds": inference_duration,
        "total_duration_seconds": (
            time.perf_counter() - started
        ),
        "segments_per_second": (
            len(segment_predictions) / inference_duration
        ),
        "checkpoint_sha256": configuration[
            "checkpoint_sha256"
        ],
        "normalization_sha256": configuration[
            "normalization_sha256"
        ],
        "threshold_frozen": True,
        "normalization_refitted": False,
        "evaluation_partition_used": True,
    }