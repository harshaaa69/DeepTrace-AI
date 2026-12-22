import tempfile
import time

from pathlib import Path

import numpy as np
import soundfile as sf

from ml.audio.preprocessing import AudioPreprocessor

from ml.audio_v2.config import (
    SAMPLE_RATE,
    NUM_SAMPLES,
    LFCC_COEFFICIENTS,
    SPECTROGRAM_FRAMES,
)

from ml.audio_v2.lfcc import LFCCExtractor

from ml.audio_v2.upload_preprocessing import (
    AudioUploadPreprocessor,
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    started = time.perf_counter()

    processor = AudioUploadPreprocessor()
    reference_segmenter = AudioPreprocessor()
    reference_extractor = LFCCExtractor()

    cases = [
        (1.0, [0]),
        (2.5, [0]),
        (4.0, [0]),
        (4.5, [0, 8000]),
        (6.0, [0, 32000]),
        (7.5, [0, 32000, 56000]),
        (10.0, [0, 32000, 64000, 96000]),
    ]

    verified_recordings = 0
    verified_segments = 0
    padded_segments = 0

    maximum_waveform_difference = 0.0
    maximum_feature_difference = 0.0

    generator = np.random.default_rng(42)

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)

        for duration, expected_starts in cases:
            sample_count = int(
                duration * SAMPLE_RATE
            )

            timestamps = (
                np.arange(sample_count)
                / SAMPLE_RATE
            )

            waveform = (
                0.2 * np.sin(
                    2 * np.pi * 220 * timestamps
                )
                + 0.1 * np.sin(
                    2 * np.pi * 440 * timestamps
                )
                + 0.01 * generator.normal(
                    size=sample_count
                )
            ).astype(np.float32)

            path = root / f"sample_{duration}.flac"

            sf.write(
                path,
                waveform,
                SAMPLE_RATE,
                subtype="PCM_16",
            )

            result = processor.process(path)

            reference_waveform, _ = sf.read(
                path,
                dtype="float32",
            )

            waveform_difference = float(
                np.max(
                    np.abs(
                        reference_waveform
                        - result["waveform"]
                    )
                )
            )

            maximum_waveform_difference = max(
                maximum_waveform_difference,
                waveform_difference,
            )

            require(
                waveform_difference == 0.0,
                "Decoded waveform mismatch.",
            )

            require(
                result["segment_count"]
                == len(expected_starts),
                "Unexpected segment count.",
            )

            require(
                not result["normalization_applied"],
                "Unexpected normalization.",
            )

            actual_starts = [
                segment["start_sample"]
                for segment in result["segments"]
            ]

            require(
                actual_starts == expected_starts,
                "Unexpected segment start positions.",
            )

            reference_segments = (
                reference_segmenter.create_segments(
                    reference_waveform
                )
            )

            for actual, reference in zip(
                result["segments"],
                reference_segments,
                strict=True,
            ):
                features = actual["features"]

                require(
                    features.shape == (
                        LFCC_COEFFICIENTS,
                        SPECTROGRAM_FRAMES,
                    ),
                    "Invalid feature dimensions.",
                )

                require(
                    features.dtype == np.float32,
                    "Invalid feature dtype.",
                )

                require(
                    np.isfinite(features).all(),
                    "Non-finite LFCC features.",
                )

                for key in (
                    "segment_index",
                    "start_sample",
                    "end_sample",
                    "valid_samples",
                    "padded_samples",
                ):
                    require(
                        actual[key] == reference[key],
                        f"Segment metadata mismatch: {key}",
                    )

                reference_features = (
                    reference_extractor.extract(
                        reference["waveform"]
                    )
                )

                difference = float(
                    np.max(
                        np.abs(
                            features
                            - reference_features
                        )
                    )
                )

                maximum_feature_difference = max(
                    maximum_feature_difference,
                    difference,
                )

                require(
                    difference <= 1e-5,
                    "Training-compatible LFCC mismatch.",
                )

                require(
                    actual["valid_samples"]
                    + actual["padded_samples"]
                    == NUM_SAMPLES,
                    "Invalid padding count.",
                )

                if actual["padded_samples"] > 0:
                    padded_segments += 1

                verified_segments += 1

            verified_recordings += 1

            print(
                f"{duration:5.1f}s | "
                f"Segments: {result['segment_count']} | "
                f"Starts: {actual_starts} | "
                "PASSED"
            )

    print("=" * 76)
    print("DeepTrace AI - Audio Upload Preprocessing Verification")
    print("=" * 76)
    print(f"Verified Recordings: {verified_recordings}")
    print(f"Verified Segments: {verified_segments}")
    print(f"Padded Segments: {padded_segments}")
    print("Feature Shape: (64, 401)")
    print("Feature Type: float32")
    print(
        f"Maximum Waveform Difference: "
        f"{maximum_waveform_difference:.12f}"
    )
    print(
        f"Maximum LFCC Difference: "
        f"{maximum_feature_difference:.12f}"
    )
    print("Segment Boundaries: VERIFIED")
    print("Complete Audio Coverage: VERIFIED")
    print("Training Feature Compatibility: VERIFIED")
    print("Normalization Applied: False")
    print("Dataset Required: False")
    print("Model Predictions Generated: False")
    print(
        f"Duration: "
        f"{time.perf_counter() - started:.3f}s"
    )
    print("Upload Preprocessing Verification: PASSED")


if __name__ == "__main__":
    main()