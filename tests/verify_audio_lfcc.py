import csv
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ml.audio.preprocessing import AudioPreprocessor

from ml.audio_v2.config import (
    ROOT,
    AUDIO_MANIFESTS,
    REPORT_DIR,
    SAMPLE_RATE,
    NUM_SAMPLES,
    N_FFT,
    HOP_LENGTH,
    LINEAR_FILTERS,
    LFCC_COEFFICIENTS,
    SPECTROGRAM_FRAMES,
)

from ml.audio_v2.lfcc import (
    LFCCExtractor,
)


OUTPUT_DIR = REPORT_DIR / "lfcc_samples"


def select_training_samples():
    with AUDIO_MANIFESTS["train"].open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        records = list(csv.DictReader(file))

    selected = {}

    for record in records:
        if record["split"] != "train":
            raise RuntimeError(
                "Unexpected dataset partition."
            )

        attack = record["attack_id"]

        if attack not in selected:
            selected[attack] = record

    if len(selected) != 7:
        raise RuntimeError(
            "Expected seven training categories."
        )

    return selected


def verify_filterbank(extractor):
    filters = extractor.filterbank

    expected_shape = (
        LINEAR_FILTERS,
        N_FFT // 2 + 1,
    )

    assert filters.shape == expected_shape

    assert filters.dtype == np.float32

    assert np.isfinite(filters).all()

    assert np.all(filters >= 0)

    assert np.allclose(
        filters.sum(axis=1),
        1.0,
        rtol=0,
        atol=1e-6,
    )

    print(
        f"Filter Bank Shape: {filters.shape}"
    )

    print("Linear Filter Bank: PASSED")


def prepare_segment(waveform, segment):
    start = int(segment["start_sample"])

    end = int(segment["end_sample"])

    samples = waveform[start:end]

    expected_valid = int(
        segment["valid_samples"]
    )

    expected_padding = int(
        segment["padded_samples"]
    )

    assert len(samples) == expected_valid

    assert (
        expected_valid + expected_padding
        == NUM_SAMPLES
    )

    padded = np.zeros(
        NUM_SAMPLES,
        dtype=np.float32,
    )

    padded[:expected_valid] = samples

    return padded


def save_preview(
    category,
    audio_id,
    waveform,
    log_mel,
    lfcc,
    valid_samples,
):
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(13, 10),
    )

    waveform_times = (
        np.arange(len(waveform))
        / SAMPLE_RATE
    )

    axes[0].plot(
        waveform_times,
        waveform,
        linewidth=0.6,
    )

    axes[0].set_title(
        "Audio Segment Waveform"
    )

    axes[0].set_xlabel(
        "Time (seconds)"
    )

    axes[0].set_ylabel(
        "Amplitude"
    )

    axes[0].set_xlim(
        0,
        NUM_SAMPLES / SAMPLE_RATE,
    )

    frame_duration = (
        HOP_LENGTH / SAMPLE_RATE
    )

    time_extent = (
        -frame_duration / 2,
        (SPECTROGRAM_FRAMES - 0.5)
        * frame_duration,
    )

    mel_image = axes[1].imshow(
        log_mel,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=(
            *time_extent,
            -0.5,
            log_mel.shape[0] - 0.5,
        ),
    )

    axes[1].set_title(
        "Log-Mel Spectrogram"
    )

    axes[1].set_xlabel(
        "Time (seconds)"
    )

    axes[1].set_ylabel(
        "Mel Frequency Band"
    )

    figure.colorbar(
        mel_image,
        ax=axes[1],
        label="Log Mel Power",
    )

    lfcc_limit = max(
        float(
            np.percentile(
                np.abs(lfcc[1:]),
                99,
            )
        ),
        1e-6,
    )

    lfcc_image = axes[2].imshow(
        lfcc[1:],
        origin="lower",
        aspect="auto",
        cmap="coolwarm",
        vmin=-lfcc_limit,
        vmax=lfcc_limit,
        extent=(
            *time_extent,
            0.5,
            LFCC_COEFFICIENTS - 0.5,
        ),
    )

    axes[2].set_title(
        "LFCC Representation (C1 to C63)"
    )

    axes[2].set_xlabel(
        "Time (seconds)"
    )

    axes[2].set_ylabel(
        "Cepstral Coefficient Index"
    )

    figure.colorbar(
        lfcc_image,
        ax=axes[2],
        label="Cepstral Coefficient",
    )

    if valid_samples < NUM_SAMPLES:
        padding_time = (
            valid_samples / SAMPLE_RATE
        )

        for axis in axes:
            axis.axvline(
                padding_time,
                color="#888888",
                linestyle="--",
                linewidth=1.5,
                label="Padding begins",
            )

            axis.legend(
                loc="upper right"
            )

    for axis in axes[1:]:
        axis.set_xlim(
            0,
            NUM_SAMPLES / SAMPLE_RATE,
        )

    figure.suptitle(
        f"{category} | {audio_id}",
        fontsize=15,
    )

    figure.tight_layout()

    figure.savefig(
        OUTPUT_DIR / f"{category}.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(figure)


def verify_recordings(
    extractor,
    preprocessor,
):
    selected = select_training_samples()

    total_segments = 0

    for attack, record in sorted(
        selected.items()
    ):
        category = (
            "Bonafide"
            if attack == "-"
            else attack
        )

        result = preprocessor.process(
            ROOT / record["path"]
        )

        waveform = result["waveform"]

        segments = result["segments"]

        print("=" * 72)
        print(f"Category: {category}")
        print(f"Audio ID: {record['audio_id']}")
        print(f"Segments: {len(segments)}")

        for index, segment in enumerate(
            segments
        ):
            samples = prepare_segment(
                waveform,
                segment,
            )

            lfcc = extractor.extract(
                samples
            )

            repeated = extractor.extract(
                samples
            )

            assert lfcc.shape == (
                LFCC_COEFFICIENTS,
                SPECTROGRAM_FRAMES,
            )

            assert lfcc.dtype == np.float32

            assert np.isfinite(lfcc).all()

            assert np.allclose(
                lfcc,
                repeated,
                rtol=1e-5,
                atol=1e-6,
            )

            assert np.ptp(lfcc) > 0

            print(
                f"Segment {index + 1} "
                f"| Shape: {lfcc.shape} "
                f"| Min: {lfcc.min():.6f} "
                f"| Max: {lfcc.max():.6f} "
                f"| PASSED"
            )

            total_segments += 1

            if index == 0:
                save_preview(
                    category,
                    record["audio_id"],
                    samples,
                    segment["spectrogram"],
                    lfcc,
                    int(segment["valid_samples"]),
                )

    return len(selected), total_segments


def verify_synthetic_signals(extractor):
    times = (
        np.arange(
            NUM_SAMPLES,
            dtype=np.float32,
        )
        / SAMPLE_RATE
    )

    low_frequency = np.sin(
        2 * np.pi * 440 * times
    ).astype(np.float32)

    high_frequency = np.sin(
        2 * np.pi * 4000 * times
    ).astype(np.float32)

    low_features = extractor.extract(
        low_frequency
    )

    high_features = extractor.extract(
        high_frequency
    )

    assert not np.allclose(
        low_features,
        high_features,
    )

    silent_features = extractor.extract(
        np.zeros(
            NUM_SAMPLES,
            dtype=np.float32,
        )
    )

    assert np.isfinite(
        silent_features
    ).all()

    print(
        "Frequency Discrimination Sanity Test: PASSED"
    )

    print(
        "Zero-Energy Numerical Stability: PASSED"
    )


def verify_invalid_inputs(extractor):
    cases = (
        np.zeros(
            NUM_SAMPLES - 1,
            dtype=np.float32,
        ),
        np.zeros(
            (2, NUM_SAMPLES),
            dtype=np.float32,
        ),
        np.full(
            NUM_SAMPLES,
            np.nan,
            dtype=np.float32,
        ),
    )

    for waveform in cases:
        try:
            extractor.extract(
                waveform
            )

        except ValueError:
            continue

        raise AssertionError(
            "Invalid LFCC input accepted."
        )

    print("Invalid Input Verification: PASSED")


def main():
    start_time = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("DeepTrace AI - LFCC Feature Verification")
    print("=" * 72)
    print(f"Sample Rate: {SAMPLE_RATE}")
    print(f"Linear Filters: {LINEAR_FILTERS}")
    print(f"LFCC Coefficients: {LFCC_COEFFICIENTS}")
    print(f"Segment Samples: {NUM_SAMPLES}")
    print(f"Spectrogram Frames: {SPECTROGRAM_FRAMES}")
    print("Dataset Partition: Training Only")

    extractor = LFCCExtractor()

    preprocessor = AudioPreprocessor()

    verify_filterbank(extractor)

    recordings, segments = verify_recordings(
        extractor,
        preprocessor,
    )

    print("=" * 72)

    verify_synthetic_signals(
        extractor
    )

    verify_invalid_inputs(
        extractor
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    print("=" * 72)
    print("LFCC Verification Summary")
    print("=" * 72)
    print(f"Verified Recordings: {recordings}")
    print(f"Generated LFCC Features: {segments}")

    print(
        f"Feature Shape: "
        f"({LFCC_COEFFICIENTS}, {SPECTROGRAM_FRAMES})"
    )

    print("Feature Data Type: Float32")
    print("Evaluation Partition Used: False")
    print(f"Total Duration: {elapsed:.3f}s")
    print(f"Preview Directory: {OUTPUT_DIR}")
    print("LFCC Feature Verification: PASSED")


if __name__ == "__main__":
    main()