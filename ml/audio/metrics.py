import numpy as np

from sklearn.metrics import roc_curve

from ml.utils.metrics import calculate_metrics


def calculate_eer(labels, scores):
    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    scores = np.asarray(
        scores,
        dtype=np.float64,
    )

    if labels.ndim != 1 or scores.ndim != 1:
        raise ValueError(
            "Expected one-dimensional labels and scores."
        )

    if labels.shape != scores.shape:
        raise ValueError(
            "Label and score count mismatch."
        )

    if set(np.unique(labels)) != {0, 1}:
        raise ValueError(
            "Both audio classes must be present."
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            "Non-finite prediction scores."
        )

    if np.any(scores < 0) or np.any(scores > 1):
        raise ValueError(
            "Prediction scores outside valid range."
        )

    false_positive_rates, true_positive_rates, thresholds = (
        roc_curve(
            labels,
            scores,
            pos_label=1,
            drop_intermediate=False,
        )
    )

    false_negative_rates = (
        1.0 - true_positive_rates
    )

    differences = (
        false_positive_rates
        - false_negative_rates
    )

    exact_matches = np.flatnonzero(
        np.abs(differences) <= 1e-12
    )

    if exact_matches.size:
        index = int(exact_matches[0])

        eer = float(
            false_positive_rates[index]
        )

    else:
        crossing = np.flatnonzero(
            differences >= 0
        )

        if crossing.size == 0:
            raise RuntimeError(
                "Unable to locate EER crossing."
            )

        right = int(crossing[0])
        left = right - 1

        if left < 0:
            raise RuntimeError(
                "Invalid EER crossing."
            )

        fraction = (
            -differences[left]
            / (
                differences[right]
                - differences[left]
            )
        )

        eer = float(
            false_positive_rates[left]
            + fraction
            * (
                false_positive_rates[right]
                - false_positive_rates[left]
            )
        )

    valid_indices = np.flatnonzero(
        np.isfinite(thresholds)
        & (thresholds >= 0)
        & (thresholds <= 1)
    )

    if valid_indices.size == 0:
        raise RuntimeError(
            "No valid EER operating threshold."
        )

    nearest_index = int(
        valid_indices[
            np.argmin(
                np.abs(
                    differences[valid_indices]
                )
            )
        ]
    )

    return {
        "eer": eer,
        "eer_threshold": float(
            thresholds[nearest_index]
        ),
        "operating_false_positive_rate": float(
            false_positive_rates[nearest_index]
        ),
        "operating_false_negative_rate": float(
            false_negative_rates[nearest_index]
        ),
    }


def aggregate_recording_predictions(
    records,
    labels,
    scores,
    indices,
):
    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    scores = np.asarray(
        scores,
        dtype=np.float64,
    )

    indices = np.asarray(
        indices,
        dtype=np.int64,
    )

    if not (
        labels.ndim == scores.ndim == indices.ndim == 1
    ):
        raise ValueError(
            "Expected one-dimensional prediction arrays."
        )

    if not (
        len(records)
        == len(labels)
        == len(scores)
        == len(indices)
    ):
        raise RuntimeError(
            "Incomplete segment prediction coverage."
        )

    if not np.array_equal(
        np.sort(indices),
        np.arange(len(records)),
    ):
        raise RuntimeError(
            "Duplicate or missing feature indices."
        )

    if not np.isfinite(scores).all():
        raise RuntimeError(
            "Non-finite segment prediction scores."
        )

    if np.any(scores < 0) or np.any(scores > 1):
        raise ValueError(
            "Segment scores outside valid range."
        )

    grouped = {}

    for label, score, index in zip(
        labels,
        scores,
        indices,
    ):
        record = records[int(index)]

        actual_label = int(record["label"])

        if int(label) != actual_label:
            raise RuntimeError(
                "Prediction label mismatch."
            )

        audio_id = record["audio_id"]

        if audio_id not in grouped:
            grouped[audio_id] = {
                "audio_id": audio_id,
                "speaker_id": record["speaker_id"],
                "attack_id": record["attack_id"],
                "audio_path": record["audio_path"],
                "label": actual_label,
                "expected_segments": int(
                    record["recording_segment_count"]
                ),
                "scores": [],
            }

        entry = grouped[audio_id]

        if entry["label"] != actual_label:
            raise RuntimeError(
                "Inconsistent recording label."
            )

        entry["scores"].append(
            float(score)
        )

    predictions = []

    for audio_id in sorted(grouped):
        entry = grouped[audio_id]

        if len(entry["scores"]) != entry["expected_segments"]:
            raise RuntimeError(
                f"Incomplete recording predictions: {audio_id}"
            )

        recording_score = float(
            np.mean(entry["scores"])
        )

        predictions.append(
            {
                "audio_id": audio_id,
                "speaker_id": entry["speaker_id"],
                "attack_id": entry["attack_id"],
                "audio_path": entry["audio_path"],
                "label": entry["label"],
                "segment_count": len(entry["scores"]),
                "fake_score": recording_score,
            }
        )

    recording_labels = np.asarray(
        [
            record["label"]
            for record in predictions
        ],
        dtype=np.int64,
    )

    recording_scores = np.asarray(
        [
            record["fake_score"]
            for record in predictions
        ],
        dtype=np.float64,
    )

    return (
        recording_labels,
        recording_scores,
        predictions,
    )


def calculate_audio_metrics(
    labels,
    scores,
    threshold=0.5,
):
    metrics = calculate_metrics(
        labels,
        scores,
        threshold=threshold,
    )

    metrics.update(
        calculate_eer(
            labels,
            scores,
        )
    )

    return metrics