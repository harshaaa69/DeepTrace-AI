import csv
import json

import numpy as np
import torch

from ml.image.config import (
    REPORT_DIR as IMAGE_REPORT_DIR,
)

from ml.video.config import (
    ROOT,
    MANIFEST_DIR,
    REPORT_DIR,
    SEQUENCE_LENGTH,
)

from ml.video.spatial_encoder import VideoSpatialEncoder

from ml.video.frame_scoring import (
    summarize_frame_scores,
)


def load_image_threshold(encoder):
    path = (
        IMAGE_REPORT_DIR / "threshold_config.json"
    )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        configuration = json.load(file)

    if configuration["dataset_split"] != "validation":
        raise RuntimeError(
            "Image threshold must use validation data."
        )

    if configuration["checkpoint_epoch"] != encoder.checkpoint_epoch:
        raise RuntimeError(
            "Image checkpoint epoch mismatch."
        )

    threshold = float(
        configuration["optimal_threshold"]
    )

    if not np.isfinite(threshold):
        raise ValueError(
            "Invalid image threshold."
        )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Image threshold outside valid range."
        )

    return threshold


def load_samples():
    path = (
        MANIFEST_DIR / "video_features_val.csv"
    )

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        records = list(
            csv.DictReader(file)
        )

    selected = {}

    for record in records:
        category = record["category"]

        if category not in selected:
            selected[category] = record

    if len(selected) != 5:
        raise RuntimeError(
            "Expected five manipulation categories."
        )

    return selected


def verify_direct_predictions(
    encoder,
    frames,
    expected_scores,
):
    inputs = encoder.prepare_frames(
        frames
    ).to(
        encoder.device
    )

    encoder.model.eval()

    with torch.inference_mode():
        logits = encoder.model(inputs)

        scores = torch.sigmoid(
            logits
        ).cpu().numpy()

    if scores.shape != expected_scores.shape:
        raise RuntimeError(
            "Direct prediction shape mismatch."
        )

    difference = float(
        np.max(
            np.abs(scores - expected_scores)
        )
    )

    if not np.allclose(
        scores,
        expected_scores,
        rtol=1e-3,
        atol=1e-4,
    ):
        raise RuntimeError(
            "Direct image prediction mismatch."
        )

    return difference


def verify_summary(
    summary,
    scores,
    threshold,
):
    assert summary["sampled_frames"] == SEQUENCE_LENGTH

    expected_count = int(
        np.sum(scores.astype(np.float64) >= threshold)
    )

    assert (
        summary["suspicious_frames"]
        == expected_count
    )

    assert len(
        summary["selected_frames"]
    ) == 3

    selected_scores = [
        frame["fake_score"]
        for frame in summary["selected_frames"]
    ]

    assert selected_scores == sorted(
        selected_scores,
        reverse=True,
    )

    assert np.isclose(
        selected_scores[0],
        np.max(scores),
    )

    expected_positions = np.argsort(
        -scores,
        kind="stable",
    )[:3].tolist()

    actual_positions = [
        frame["sequence_position"]
        for frame in summary["selected_frames"]
    ]

    assert actual_positions == expected_positions

    for frame in summary["frames"]:
        expected_prediction = (
            "Fake"
            if frame["fake_score"] >= threshold
            else "Real"
        )

        assert (
            frame["prediction"]
            == expected_prediction
        )

        assert np.isclose(
            frame["fake_score"]
            + frame["real_score"],
            1.0,
        )


def verify_invalid_inputs():
    cases = [
        (
            np.asarray([0.1, np.nan]),
            np.asarray([0, 1]),
            np.asarray([0.0, 1.0]),
            0.5,
        ),
        (
            np.asarray([0.1, 1.5]),
            np.asarray([0, 1]),
            np.asarray([0.0, 1.0]),
            0.5,
        ),
        (
            np.asarray([0.1, 0.9]),
            np.asarray([1, 0]),
            np.asarray([0.0, 1.0]),
            0.5,
        ),
        (
            np.asarray([0.1, 0.9]),
            np.asarray([0, 1]),
            np.asarray([0.0, 1.0]),
            1.5,
        ),
    ]

    for scores, indices, times, threshold in cases:
        try:
            summarize_frame_scores(
                scores,
                indices,
                times,
                threshold,
            )

        except ValueError:
            continue

        raise AssertionError(
            "Invalid frame scoring input was accepted."
        )

    print("Invalid Input Verification: PASSED")


def main():
    print(
        "DeepTrace AI - Video Frame Scoring Verification"
    )

    print("=" * 72)

    encoder = VideoSpatialEncoder()

    threshold = load_image_threshold(
        encoder
    )

    samples = load_samples()

    print(f"Device: {encoder.device}")
    print(f"Image Checkpoint Epoch: {encoder.checkpoint_epoch}")
    print(f"Frame Classification Threshold: {threshold:.6f}")
    print("Selected Frames Per Video: 3")

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {}

    for category, record in samples.items():
        if (
            record["encoder_checkpoint_sha256"]
            != encoder.checkpoint_hash
        ):
            raise RuntimeError(
                "Spatial encoder checkpoint mismatch."
            )

        with np.load(
            ROOT / record["sequence_path"],
            allow_pickle=False,
        ) as sequence:
            frames = sequence["frames"]

        with np.load(
            ROOT / record["path"],
            allow_pickle=False,
        ) as data:
            scores = data["frame_fake_scores"]
            indices = data["frame_indices"]
            timestamps = data["timestamps"]

        difference = verify_direct_predictions(
            encoder,
            frames,
            scores,
        )

        summary = summarize_frame_scores(
            scores,
            indices,
            timestamps,
            threshold,
            top_k=3,
        )

        verify_summary(
            summary,
            scores,
            threshold,
        )

        results[category] = {
            "video_path": record["video_path"],
            "actual_label": int(record["label"]),
            **summary,
        }

        print("=" * 72)
        print(f"Category: {category}")
        print(f"Video: {record['video_path']}")
        print(f"Sampled Frames: {summary['sampled_frames']}")
        print(f"Suspicious Frames: {summary['suspicious_frames']}")
        print(f"Mean Fake Score: {summary['mean_fake_score']:.6f}")
        print(f"Maximum Fake Score: {summary['maximum_fake_score']:.6f}")
        print(f"Direct Prediction Difference: {difference:.8f}")

        print("-" * 72)
        print("Selected Frames")

        for frame in summary["selected_frames"]:
            print(
                f"Rank {frame['rank']} "
                f"| Frame {frame['frame_index']} "
                f"| Time {frame['timestamp_seconds']:.3f}s "
                f"| Fake Score {frame['fake_score']:.6f} "
                f"| {frame['prediction']}"
            )

        print("Frame Scoring: PASSED")

    print("=" * 72)

    verify_invalid_inputs()

    output_path = (
        REPORT_DIR / "frame_scoring_verification.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False,
        )

    print("=" * 72)
    print(f"Verified Videos: {len(results)}")
    print(f"Verified Frames: {len(results) * SEQUENCE_LENGTH}")
    print(f"Selected Frames: {len(results) * 3}")
    print(f"Verification Report: {output_path}")
    print("Video Frame Scoring Verification: PASSED")


if __name__ == "__main__":
    main()