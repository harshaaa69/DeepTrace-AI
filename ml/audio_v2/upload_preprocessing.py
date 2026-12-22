import time

import numpy as np

from ml.audio.preprocessing import AudioPreprocessor

from ml.audio_v2.decoder import AudioDecoder

from ml.audio_v2.lfcc import LFCCExtractor

from ml.audio_v2.config import (
    SAMPLE_RATE,
    NUM_SAMPLES,
    STRIDE_SAMPLES,
    LFCC_COEFFICIENTS,
    SPECTROGRAM_FRAMES,
)


class AudioUploadPreprocessor:
    def __init__(self):
        self.decoder = AudioDecoder()
        self.segmenter = AudioPreprocessor()
        self.extractor = LFCCExtractor()

    def validate_segments(self, segments, waveform):
        if not segments:
            raise RuntimeError(
                "No audio segments generated."
            )

        previous_start = -1

        for index, segment in enumerate(segments):
            start = segment["start_sample"]
            end = segment["end_sample"]
            valid = segment["valid_samples"]
            padded = segment["padded_samples"]

            samples = segment["waveform"]

            if segment["segment_index"] != index:
                raise RuntimeError(
                    "Invalid segment index."
                )

            if not 0 <= start < end <= len(waveform):
                raise RuntimeError(
                    "Invalid segment boundaries."
                )

            if start <= previous_start:
                raise RuntimeError(
                    "Invalid segment ordering."
                )

            if previous_start >= 0:
                if start - previous_start > STRIDE_SAMPLES:
                    raise RuntimeError(
                        "Unexpected segmentation gap."
                    )

            if valid != end - start:
                raise RuntimeError(
                    "Invalid valid sample count."
                )

            if valid + padded != NUM_SAMPLES:
                raise RuntimeError(
                    "Invalid segment padding."
                )

            if samples.shape != (NUM_SAMPLES,):
                raise RuntimeError(
                    "Invalid segment waveform shape."
                )

            if samples.dtype != np.float32:
                raise RuntimeError(
                    "Invalid segment waveform type."
                )

            if not np.isfinite(samples).all():
                raise RuntimeError(
                    "Non-finite segment waveform."
                )

            if not np.array_equal(
                samples[:valid],
                waveform[start:end],
            ):
                raise RuntimeError(
                    "Segment waveform alignment mismatch."
                )

            if padded and np.any(samples[valid:] != 0):
                raise RuntimeError(
                    "Non-zero segment padding."
                )

            previous_start = start

        if segments[0]["start_sample"] != 0:
            raise RuntimeError(
                "Initial audio samples are missing."
            )

        if segments[-1]["end_sample"] != len(waveform):
            raise RuntimeError(
                "Final audio samples are missing."
            )

    def extract_features(self, segments):
        processed = []

        for segment in segments:
            features = self.extractor.extract(
                segment["waveform"]
            )

            if features.shape != (
                LFCC_COEFFICIENTS,
                SPECTROGRAM_FRAMES,
            ):
                raise RuntimeError(
                    "Invalid LFCC feature dimensions."
                )

            if features.dtype != np.float32:
                raise RuntimeError(
                    "Invalid LFCC feature type."
                )

            if not np.isfinite(features).all():
                raise RuntimeError(
                    "Non-finite LFCC features."
                )

            processed.append(
                {
                    key: value
                    for key, value in segment.items()
                    if key != "waveform"
                }
                | {
                    "features": features,
                }
            )

        return processed

    def process(self, audio_path):
        started = time.perf_counter()

        waveform, metadata = self.decoder.decode(
            audio_path
        )

        decoding_duration = (
            time.perf_counter() - started
        )

        segmentation_started = time.perf_counter()

        segments = self.segmenter.create_segments(
            waveform
        )

        self.validate_segments(
            segments,
            waveform,
        )

        segmentation_duration = (
            time.perf_counter()
            - segmentation_started
        )

        extraction_started = time.perf_counter()

        processed = self.extract_features(
            segments
        )

        extraction_duration = (
            time.perf_counter()
            - extraction_started
        )

        return {
            "metadata": metadata,
            "waveform": waveform,
            "segments": processed,
            "segment_count": len(processed),
            "feature_configuration": {
                "representation": "lfcc",
                "sample_rate": SAMPLE_RATE,
                "segment_samples": NUM_SAMPLES,
                "stride_samples": STRIDE_SAMPLES,
                "segment_duration_seconds": (
                    NUM_SAMPLES / SAMPLE_RATE
                ),
                "stride_duration_seconds": (
                    STRIDE_SAMPLES / SAMPLE_RATE
                ),
                "feature_rows": LFCC_COEFFICIENTS,
                "feature_columns": SPECTROGRAM_FRAMES,
                "feature_dtype": "float32",
            },
            "normalization_applied": False,
            "timings": {
                "decoding_seconds": decoding_duration,
                "segmentation_seconds": segmentation_duration,
                "feature_extraction_seconds": extraction_duration,
                "total_seconds": (
                    time.perf_counter() - started
                ),
            },
        }