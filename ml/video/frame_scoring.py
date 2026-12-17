import numpy as np

def summarize_frame_scores(
    frame_scores,
    frame_indices,
    timestamps,
    threshold,
    top_k=3,
):
    scores = np.asarray(
        frame_scores,
        dtype=np.float64,
    )

    indices = np.asarray(
        frame_indices
    )

    times = np.asarray(
        timestamps,
        dtype=np.float64,
    )

    threshold = float(threshold)

    if scores.ndim != 1 or scores.size == 0:
        raise ValueError(
            "Invalid frame score sequence."
        )

    if indices.shape != scores.shape:
        raise ValueError(
            "Frame index count mismatch."
        )

    if times.shape != scores.shape:
        raise ValueError(
            "Timestamp count mismatch."
        )

    if not np.issubdtype(
        indices.dtype,
        np.integer,
    ):
        raise ValueError(
            "Frame indices must be integers."
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            "Non-finite frame scores."
        )

    if not np.isfinite(times).all():
        raise ValueError(
            "Non-finite timestamps."
        )

    if np.any(scores < 0) or np.any(scores > 1):
        raise ValueError(
            "Frame scores outside valid range."
        )

    if np.any(indices < 0) or np.any(times < 0):
        raise ValueError(
            "Negative temporal metadata."
        )

    if not np.all(np.diff(indices) > 0):
        raise ValueError(
            "Invalid frame ordering."
        )

    if not np.all(np.diff(times) > 0):
        raise ValueError(
            "Invalid timestamp ordering."
        )

    if not np.isfinite(threshold):
        raise ValueError(
            "Non-finite classification threshold."
        )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Invalid classification threshold."
        )

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
    ):
        raise ValueError(
            "Top-k must be a positive integer."
        )

    frames = []

    for position in range(len(scores)):
        fake_score = float(
            scores[position]
        )

        frames.append(
            {
                "sequence_position": position,
                "frame_index": int(indices[position]),
                "timestamp_seconds": float(times[position]),
                "fake_score": fake_score,
                "real_score": 1.0 - fake_score,
                "prediction": (
                    "Fake"
                    if fake_score >= threshold
                    else "Real"
                ),
                "above_threshold": (
                    fake_score >= threshold
                ),
            }
        )

    ranked_positions = np.argsort(
        -scores,
        kind="stable",
    )

    selected_positions = ranked_positions[
        :min(top_k, len(scores))
    ]

    selected_frames = []

    for rank, position in enumerate(
        selected_positions,
        start=1,
    ):
        selected_frames.append(
            {
                "rank": rank,
                **frames[int(position)],
            }
        )

    suspicious_count = int(
        np.sum(scores >= threshold)
    )

    return {
        "scoring_method": (
            "EfficientNet-B0 Frame Classification"
        ),
        "frame_threshold": threshold,
        "sampled_frames": len(scores),
        "suspicious_frames": suspicious_count,
        "below_threshold_frames": (
            len(scores) - suspicious_count
        ),
        "suspicious_frame_ratio": (
            suspicious_count / len(scores)
        ),
        "mean_fake_score": float(
            np.mean(scores)
        ),
        "median_fake_score": float(
            np.median(scores)
        ),
        "maximum_fake_score": float(
            np.max(scores)
        ),
        "minimum_fake_score": float(
            np.min(scores)
        ),
        "score_standard_deviation": float(
            np.std(scores)
        ),
        "frames": frames,
        "selected_frames": selected_frames,
    }