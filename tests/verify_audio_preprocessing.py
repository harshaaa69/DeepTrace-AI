import csv
import json
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ml.audio.config import (
    ROOT,
    AUDIO_MANIFESTS,
    REPORT_DIR,
    SAMPLE_RATE,
    NUM_SAMPLES,
    STRIDE_SAMPLES,
    N_MELS,
    SPECTROGRAM_FRAMES,
    HOP_LENGTH,
    LOG_EPSILON,
)

from ml.audio.preprocessing import AudioPreprocessor


def load_training_samples():
    with AUDIO_MANIFESTS["train"].open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        records = list(
            csv.DictReader(file)
        )

    selected = {}

    for record in records:
        category = (
            "Bonafide"
            if record["class_name"] == "bonafide"
            else record["attack_id"]
        )

        if category not in selected:
            selected[category] = record

    if len(selected) != 7:
        raise RuntimeError(
            "Expected one bona fide and six spoof attack samples."
        )

    return selected


def verify_segments(result):
    waveform = result["waveform"]
    segments = result["segments"]

    coverage = np.zeros(
        len(waveform),
        dtype=bool,
    )

    for segment in segments:
        start = segment["start_sample"]
        end = segment["end_sample"]

        assert 0 <= start < end <= len(waveform)

        assert segment["valid_samples"] == end - start

        assert (
            segment["valid_samples"]
            + segment["padded_samples"]
            == NUM_SAMPLES
        )

        assert np.isclose(
            segment["start_seconds"],
            start / SAMPLE_RATE,
        )

        assert np.isclose(
            segment["end_seconds"],
            end / SAMPLE_RATE,
        )

        spectrogram = segment["spectrogram"]

        assert spectrogram.shape == (
            N_MELS,
            SPECTROGRAM_FRAMES,
        )

        assert spectrogram.dtype == np.float32
        assert np.isfinite(spectrogram).all()

        coverage[start:end] = True

    assert coverage.all()

    assert result["segment_count"] == len(segments)


def verify_synthetic_segments(preprocessor):
    test_lengths = (
        8000,
        NUM_SAMPLES - 1,
        NUM_SAMPLES,
        NUM_SAMPLES + 1,
        NUM_SAMPLES + STRIDE_SAMPLES,
        SAMPLE_RATE * 10,
    )

    print("=" * 72)
    print("Synthetic Segmentation Verification")
    print("=" * 72)

    for length in test_lengths:
        timestamps = np.arange(
            length,
            dtype=np.float32,
        ) / SAMPLE_RATE

        waveform = np.asarray(
            0.5 * np.sin(
                2 * np.pi * 440 * timestamps
            ),
            dtype=np.float32,
        )

        segments = preprocessor.create_segments(
            waveform
        )

        coverage = np.zeros(
            length,
            dtype=bool,
        )

        for segment in segments:
            start = segment["start_sample"]
            end = segment["end_sample"]
            valid = segment["valid_samples"]

            coverage[start:end] = True

            assert np.array_equal(
                segment["waveform"][:valid],
                waveform[start:end],
            )

            assert segment["waveform"].shape == (
                NUM_SAMPLES,
            )

            if segment["padded_samples"] > 0:
                assert np.all(
                    segment["waveform"][valid:] == 0
                )

            spectrogram = preprocessor.extract_log_mel(
                segment["waveform"]
            )

            assert spectrogram.shape == (
                N_MELS,
                SPECTROGRAM_FRAMES,
            )

        assert coverage.all()

        assert segments[0]["start_sample"] == 0
        assert segments[-1]["end_sample"] == length

        print(
            f"Duration: {length / SAMPLE_RATE:.5f}s "
            f"| Segments: {len(segments)} "
            f"| Full Coverage: PASSED"
        )


def verify_invalid_audio(preprocessor):
    invalid_waveforms = [
        np.asarray([], dtype=np.float32),
        np.zeros(16000, dtype=np.float32),
        np.asarray([0.1, np.nan], dtype=np.float32),
        np.asarray([0.1, np.inf], dtype=np.float32),
        np.ones((100, 2), dtype=np.float32),
    ]

    for waveform in invalid_waveforms:
        try:
            preprocessor.create_segments(waveform)

        except ValueError:
            continue

        raise AssertionError(
            "Invalid waveform was accepted."
        )

    print("Invalid Audio Verification: PASSED")


def save_preview(category, record, result, output_dir):
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(11, 7),
    )

    waveform = result["waveform"]

    timestamps = (
        np.arange(len(waveform)) / SAMPLE_RATE
    )

    axes[0].plot(
        timestamps,
        waveform,
        linewidth=0.7,
    )

    axes[0].set_title(
        "Original Audio Waveform"
    )

    axes[0].set_xlabel("Time (seconds)")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(alpha=0.2)

    first_segment = result["segments"][0]

    spectrogram = first_segment["spectrogram"]

    valid_duration = (
        first_segment["valid_samples"] / SAMPLE_RATE
    )

    image = axes[1].imshow(
        spectrogram,
        origin="lower",
        aspect="auto",
        extent=(
            0,
            (SPECTROGRAM_FRAMES - 1)
            * HOP_LENGTH / SAMPLE_RATE,
            -0.5,
            N_MELS - 0.5,
        ),
        vmin=float(np.log(LOG_EPSILON)),
        cmap="magma",
    )

    if first_segment["padded_samples"] > 0:
        axes[1].axvline(
            valid_duration,
            color="white",
            linestyle="--",
            label="Padding begins",
        )

        axes[1].legend()

    axes[1].set_title(
        "First Segment - Log-Mel Spectrogram"
    )

    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Mel frequency band")

    figure.colorbar(
        image,
        ax=axes[1],
        label="Natural log Mel power",
    )

    figure.suptitle(
        f"{category} | {record['audio_id']}"
    )

    figure.tight_layout()

    output_path = (
        output_dir / f"{category}.png"
    )

    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)

    return output_path


def main():
    print(
        "DeepTrace AI - Audio Preprocessing Verification"
    )

    print("=" * 72)

    start_time = time.perf_counter()

    preprocessor = AudioPreprocessor()

    samples = load_training_samples()

    output_dir = (
        REPORT_DIR / "preprocessing_samples"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Sampling Rate: {SAMPLE_RATE}")
    print(f"Segment Samples: {NUM_SAMPLES}")
    print(f"Stride Samples: {STRIDE_SAMPLES}")
    print(f"Mel Bands: {N_MELS}")
    print(f"Spectrogram Frames: {SPECTROGRAM_FRAMES}")
    print("Feature Type: Float32 Log-Mel Power")

    results = {}

    total_segments = 0

    for category, record in samples.items():
        result = preprocessor.process(
            ROOT / record["path"]
        )

        verify_segments(result)

        preview_path = save_preview(
            category,
            record,
            result,
            output_dir,
        )

        total_segments += result["segment_count"]

        first_feature = result[
            "segments"
        ][0]["spectrogram"]

        results[category] = {
            "audio_id": record["audio_id"],
            "speaker_id": record["speaker_id"],
            "label": int(record["label"]),
            "metadata": result["metadata"],
            "segment_count": result["segment_count"],
            "spectrogram_shape": list(
                first_feature.shape
            ),
            "segments": [
                {
                    key: value
                    for key, value in segment.items()
                    if key != "spectrogram"
                }
                for segment in result["segments"]
            ],
            "preview": preview_path.name,
        }

        print("=" * 72)
        print(f"Category: {category}")
        print(f"Audio ID: {record['audio_id']}")

        print(
            f"Original Duration: "
            f"{result['metadata']['duration_seconds']:.4f}s"
        )

        print(
            f"Generated Segments: "
            f"{result['segment_count']}"
        )

        for segment in result["segments"]:
            print(
                f"Segment {segment['segment_index'] + 1} "
                f"| Start: {segment['start_seconds']:.3f}s "
                f"| End: {segment['end_seconds']:.3f}s "
                f"| Padding: {segment['padded_samples']}"
            )

        print(f"Spectrogram Shape: {first_feature.shape}")
        print(f"Spectrogram Type: {first_feature.dtype}")
        print(f"Minimum Value: {first_feature.min():.6f}")
        print(f"Maximum Value: {first_feature.max():.6f}")
        print("Full Waveform Coverage: PASSED")
        print("Audio Preprocessing: PASSED")

    verify_synthetic_segments(
        preprocessor
    )

    verify_invalid_audio(
        preprocessor
    )

    elapsed = time.perf_counter() - start_time

    report_path = (
        output_dir / "verification_summary.json"
    )

    with report_path.open(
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
    print("Audio Preprocessing Verification Summary")
    print("=" * 72)
    print(f"Verified Training Recordings: {len(results)}")
    print(f"Generated Spectrograms: {total_segments}")
    print("Spectrogram Shape: (128, 401)")
    print("Feature Data Type: Float32")
    print(f"Total Duration: {elapsed:.3f}s")
    print(f"Preview Directory: {output_dir}")
    print(f"Verification Report: {report_path}")
    print("Audio Preprocessing Verification: PASSED")


if __name__ == "__main__":
    main()