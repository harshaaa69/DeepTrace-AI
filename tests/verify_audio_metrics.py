import numpy as np

from ml.audio.metrics import (
    calculate_eer,
    aggregate_recording_predictions,
    calculate_audio_metrics,
)


def verify_eer():
    labels = np.asarray(
        [0, 0, 1, 1],
        dtype=np.int64,
    )

    cases = (
        (
            "Perfect Classification",
            [0.1, 0.2, 0.8, 0.9],
            0.0,
        ),
        (
            "Completely Reversed Classification",
            [0.9, 0.8, 0.2, 0.1],
            1.0,
        ),
        (
            "Identical Classification Scores",
            [0.5, 0.5, 0.5, 0.5],
            0.5,
        ),
        (
            "Partially Overlapping Scores",
            [0.1, 0.8, 0.4, 0.9],
            0.5,
        ),
    )

    for name, scores, expected in cases:
        result = calculate_eer(
            labels,
            scores,
        )

        assert np.isclose(
            result["eer"],
            expected,
            atol=1e-8,
        )

        assert (
            0 <= result["eer_threshold"] <= 1
        )

        print(
            f"{name} "
            f"| EER: {result['eer'] * 100:.2f}% "
            f"| PASSED"
        )


def verify_recording_aggregation():
    records = [
        {
            "audio_id": "audio_001",
            "speaker_id": "speaker_001",
            "attack_id": "-",
            "audio_path": "audio_001.flac",
            "label": "0",
            "recording_segment_count": "2",
        },
        {
            "audio_id": "audio_001",
            "speaker_id": "speaker_001",
            "attack_id": "-",
            "audio_path": "audio_001.flac",
            "label": "0",
            "recording_segment_count": "2",
        },
        {
            "audio_id": "audio_002",
            "speaker_id": "speaker_002",
            "attack_id": "A01",
            "audio_path": "audio_002.flac",
            "label": "1",
            "recording_segment_count": "3",
        },
        {
            "audio_id": "audio_002",
            "speaker_id": "speaker_002",
            "attack_id": "A01",
            "audio_path": "audio_002.flac",
            "label": "1",
            "recording_segment_count": "3",
        },
        {
            "audio_id": "audio_002",
            "speaker_id": "speaker_002",
            "attack_id": "A01",
            "audio_path": "audio_002.flac",
            "label": "1",
            "recording_segment_count": "3",
        },
    ]

    indices = [3, 0, 4, 1, 2]

    labels = [1, 0, 1, 0, 1]

    scores = [
        0.8,
        0.1,
        0.9,
        0.3,
        0.7,
    ]

    (
        recording_labels,
        recording_scores,
        predictions,
    ) = aggregate_recording_predictions(
        records,
        labels,
        scores,
        indices,
    )

    assert len(predictions) == 2

    assert np.array_equal(
        recording_labels,
        [0, 1],
    )

    assert np.allclose(
        recording_scores,
        [0.2, 0.8],
    )

    assert predictions[0]["segment_count"] == 2

    assert predictions[1]["segment_count"] == 3

    metrics = calculate_audio_metrics(
        recording_labels,
        recording_scores,
    )

    assert np.isclose(
        metrics["accuracy"],
        1.0,
    )

    assert np.isclose(
        metrics["eer"],
        0.0,
    )

    print("Shuffled Feature Index Aggregation: PASSED")
    print("Recording-Level Score Aggregation: PASSED")
    print("Recording-Level Classification Metrics: PASSED")

    try:
        aggregate_recording_predictions(
            records,
            labels,
            scores,
            [0, 0, 1, 2, 3],
        )

    except RuntimeError:
        print("Duplicate Feature Index Rejection: PASSED")

    else:
        raise AssertionError(
            "Duplicate feature index was accepted."
        )


def verify_invalid_eer_inputs():
    cases = (
        ([0, 0], [0.1, 0.2]),
        ([0, 1], [0.1, np.nan]),
        ([0, 1], [0.1, 1.5]),
        ([0, 1], [0.1]),
    )

    for labels, scores in cases:
        try:
            calculate_eer(
                labels,
                scores,
            )

        except ValueError:
            continue

        raise AssertionError(
            "Invalid EER input was accepted."
        )

    print("Invalid EER Input Verification: PASSED")


def main():
    print("DeepTrace AI - Audio Metrics Verification")
    print("=" * 72)

    verify_eer()

    verify_recording_aggregation()

    verify_invalid_eer_inputs()

    print("=" * 72)
    print("Audio Metrics Verification: PASSED")


if __name__ == "__main__":
    main()