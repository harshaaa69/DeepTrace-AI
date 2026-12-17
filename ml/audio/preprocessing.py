from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from ml.audio.config import (
    SAMPLE_RATE,
    NUM_SAMPLES,
    STRIDE_SAMPLES,
    N_MELS,
    N_FFT,
    WIN_LENGTH,
    HOP_LENGTH,
    F_MIN,
    F_MAX,
    MEL_POWER,
    LOG_EPSILON,
    SPECTROGRAM_FRAMES,
)


class AudioPreprocessor:
    def __init__(self):
        self.sample_rate = SAMPLE_RATE
        self.segment_samples = NUM_SAMPLES
        self.stride_samples = STRIDE_SAMPLES

        self.mel_filter = librosa.filters.mel(
            sr=SAMPLE_RATE,
            n_fft=N_FFT,
            n_mels=N_MELS,
            fmin=F_MIN,
            fmax=F_MAX,
            htk=False,
            norm="slaney",
            dtype=np.float32,
        )

    def validate_waveform(self, waveform):
        if not isinstance(waveform, np.ndarray):
            raise TypeError(
                "Expected a NumPy waveform."
            )

        if waveform.ndim != 1:
            raise ValueError(
                "Expected a mono waveform."
            )

        if waveform.size == 0:
            raise ValueError(
                "Audio waveform is empty."
            )

        if not np.isfinite(waveform).all():
            raise ValueError(
                "Non-finite audio samples detected."
            )

        if not np.any(waveform):
            raise ValueError(
                "Completely silent audio waveform."
            )

    def load_audio(self, audio_path):
        audio_path = Path(audio_path)

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        waveform, original_sample_rate = sf.read(
            audio_path,
            dtype="float32",
            always_2d=True,
        )

        original_channels = waveform.shape[1]
        original_samples = waveform.shape[0]

        if original_sample_rate <= 0:
            raise ValueError(
                "Invalid source sampling rate."
            )

        if original_samples == 0:
            raise ValueError(
                "Empty source audio."
            )

        waveform = np.mean(
            waveform,
            axis=1,
            dtype=np.float32,
        )

        if original_sample_rate != self.sample_rate:
            waveform = librosa.resample(
                waveform,
                orig_sr=original_sample_rate,
                target_sr=self.sample_rate,
            )

        waveform = np.ascontiguousarray(
            waveform,
            dtype=np.float32,
        )

        self.validate_waveform(waveform)

        metadata = {
            "original_sample_rate": int(
                original_sample_rate
            ),
            "original_channels": int(
                original_channels
            ),
            "original_samples": int(
                original_samples
            ),
            "original_duration_seconds": (
                original_samples / original_sample_rate
            ),
            "sample_rate": self.sample_rate,
            "channels": 1,
            "num_samples": int(len(waveform)),
            "duration_seconds": (
                len(waveform) / self.sample_rate
            ),
        }

        return waveform, metadata

    def get_segment_starts(self, num_samples):
        if num_samples <= 0:
            raise ValueError(
                "Invalid waveform length."
            )

        if num_samples <= self.segment_samples:
            return [0]

        final_start = (
            num_samples - self.segment_samples
        )

        starts = list(
            range(
                0,
                final_start + 1,
                self.stride_samples,
            )
        )

        if starts[-1] != final_start:
            starts.append(final_start)

        return starts

    def create_segments(self, waveform):
        self.validate_waveform(waveform)

        starts = self.get_segment_starts(
            len(waveform)
        )

        segments = []

        for index, start in enumerate(starts):
            end = min(
                start + self.segment_samples,
                len(waveform),
            )

            segment = waveform[start:end].copy()

            valid_samples = len(segment)

            padded_samples = (
                self.segment_samples - valid_samples
            )

            if padded_samples > 0:
                segment = np.pad(
                    segment,
                    (0, padded_samples),
                    mode="constant",
                )

            segment = np.ascontiguousarray(
                segment,
                dtype=np.float32,
            )

            if segment.shape != (
                self.segment_samples,
            ):
                raise RuntimeError(
                    "Invalid audio segment shape."
                )

            segments.append(
                {
                    "segment_index": index,
                    "start_sample": int(start),
                    "end_sample": int(end),
                    "start_seconds": (
                        start / self.sample_rate
                    ),
                    "end_seconds": (
                        end / self.sample_rate
                    ),
                    "valid_samples": int(
                        valid_samples
                    ),
                    "padded_samples": int(
                        padded_samples
                    ),
                    "waveform": segment,
                }
            )

        return segments

    def extract_log_mel(self, waveform):
        if waveform.shape != (
            self.segment_samples,
        ):
            raise ValueError(
                "Unexpected audio segment length."
            )

        if not np.isfinite(waveform).all():
            raise ValueError(
                "Non-finite audio segment."
            )

        stft = librosa.stft(
            waveform,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH,
            window="hann",
            center=True,
            pad_mode="constant",
        )

        power_spectrogram = (
            np.abs(stft) ** MEL_POWER
        )

        mel_spectrogram = (
            self.mel_filter @ power_spectrogram
        )

        log_mel = np.log(
            np.maximum(
                mel_spectrogram,
                LOG_EPSILON,
            )
        )

        log_mel = np.ascontiguousarray(
            log_mel,
            dtype=np.float32,
        )

        expected_shape = (
            N_MELS,
            SPECTROGRAM_FRAMES,
        )

        if log_mel.shape != expected_shape:
            raise RuntimeError(
                f"Unexpected spectrogram shape: {log_mel.shape}"
            )

        if not np.isfinite(log_mel).all():
            raise RuntimeError(
                "Non-finite Log-Mel features detected."
            )

        return log_mel

    def process(self, audio_path):
        waveform, metadata = self.load_audio(
            audio_path
        )

        segments = self.create_segments(
            waveform
        )

        processed_segments = []

        for segment in segments:
            spectrogram = self.extract_log_mel(
                segment["waveform"]
            )

            processed_segments.append(
                {
                    key: value
                    for key, value in segment.items()
                    if key != "waveform"
                }
                | {
                    "spectrogram": spectrogram,
                }
            )

        return {
            "metadata": metadata,
            "waveform": waveform,
            "segment_count": len(processed_segments),
            "segments": processed_segments,
        }