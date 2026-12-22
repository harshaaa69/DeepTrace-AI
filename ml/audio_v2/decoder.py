import hashlib
import json
import math
import shutil
import subprocess

from pathlib import Path

import numpy as np

from ml.audio_v2.config import SAMPLE_RATE


SUPPORTED_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".flac",
    ".m4a",
    ".aac",
    ".ogg",
}

MAX_FILE_SIZE = 100 * 1024 * 1024
MAX_DURATION_SECONDS = 300
MIN_DURATION_SECONDS = 1
PROBE_TIMEOUT_SECONDS = 30
DECODE_TIMEOUT_SECONDS = 120
MINIMUM_RMS = 1e-6


class AudioInputError(ValueError):
    pass


class AudioDecoder:
    def __init__(self):
        self.ffmpeg = shutil.which("ffmpeg")
        self.ffprobe = shutil.which("ffprobe")

        if not self.ffmpeg or not self.ffprobe:
            raise RuntimeError(
                "FFmpeg and FFprobe must be installed."
            )

    def validate_path(self, audio_path):
        path = Path(audio_path).expanduser().resolve()

        if not path.is_file():
            raise AudioInputError(
                "Audio file does not exist."
            )

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise AudioInputError(
                f"Unsupported audio format: {path.suffix}"
            )

        size = path.stat().st_size

        if size == 0:
            raise AudioInputError(
                "Audio file is empty."
            )

        if size > MAX_FILE_SIZE:
            raise AudioInputError(
                "Audio file exceeds the 100 MB limit."
            )

        return path

    def calculate_hash(self, path):
        with path.open("rb") as file:
            return hashlib.file_digest(
                file,
                "sha256",
            ).hexdigest()

    def execute(self, command, timeout):
        try:
            result = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
            )

        except subprocess.TimeoutExpired as error:
            raise AudioInputError(
                "Audio processing timed out."
            ) from error

        if result.returncode != 0:
            message = result.stderr.decode(
                "utf-8",
                errors="replace",
            ).strip()

            raise AudioInputError(
                f"Audio processing failed: {message[:500]}"
            )

        return result.stdout

    def parse_duration(self, value):
        try:
            duration = float(value)

        except (TypeError, ValueError):
            return None

        if not math.isfinite(duration) or duration <= 0:
            return None

        return duration

    def probe(self, path):
        if self.ffprobe is None:
            raise RuntimeError("FFprobe is unavailable.")

        output = self.execute(
            [
                self.ffprobe,
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-select_streams",
                "a:0",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(path),
            ],
            PROBE_TIMEOUT_SECONDS,
        )

        try:
            information = json.loads(output)

        except json.JSONDecodeError as error:
            raise AudioInputError(
                "Unable to read audio metadata."
            ) from error

        streams = information.get("streams", [])

        if not streams:
            raise AudioInputError(
                "No audio stream detected."
            )

        stream = streams[0]
        container = information.get("format", {})

        try:
            sample_rate = int(stream["sample_rate"])
            channels = int(stream["channels"])

        except (KeyError, TypeError, ValueError) as error:
            raise AudioInputError(
                "Invalid audio stream metadata."
            ) from error

        if sample_rate <= 0 or channels <= 0:
            raise AudioInputError(
                "Invalid sample rate or channel count."
            )

        duration = self.parse_duration(
            stream.get("duration")
        )

        if duration is None:
            duration = self.parse_duration(
                container.get("duration")
            )

        if (
            duration is not None
            and duration > MAX_DURATION_SECONDS
        ):
            raise AudioInputError(
                "Audio exceeds the 300-second duration limit."
            )

        return {
            "codec": stream.get("codec_name", "unknown"),
            "container_format": container.get(
                "format_name",
                "unknown",
            ),
            "original_sample_rate": sample_rate,
            "original_channels": channels,
            "reported_duration_seconds": duration,
        }

    def decode_waveform(self, path):
        if self.ffmpeg is None:
            raise RuntimeError("FFmpeg is unavailable.")

        output = self.execute(
            [
                self.ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-xerror",
                "-protocol_whitelist",
                "file",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-vn",
                "-sn",
                "-dn",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-t",
                str(MAX_DURATION_SECONDS + 1),
                "-c:a",
                "pcm_f32le",
                "-f",
                "f32le",
                "pipe:1",
            ],
            DECODE_TIMEOUT_SECONDS,
        )

        if len(output) == 0 or len(output) % 4 != 0:
            raise AudioInputError(
                "Invalid decoded audio data."
            )

        waveform = np.frombuffer(
            output,
            dtype="<f4",
        ).astype(
            np.float32,
            copy=True,
        )

        return np.ascontiguousarray(waveform)

    def validate_waveform(self, waveform):
        if waveform.ndim != 1 or waveform.size == 0:
            raise AudioInputError(
                "Expected non-empty mono audio."
            )

        if not np.isfinite(waveform).all():
            raise AudioInputError(
                "Audio contains non-finite samples."
            )

        duration = len(waveform) / SAMPLE_RATE

        if duration < MIN_DURATION_SECONDS:
            raise AudioInputError(
                "Audio must be at least one second long."
            )

        if duration > MAX_DURATION_SECONDS:
            raise AudioInputError(
                "Audio exceeds the duration limit."
            )

        rms = float(
            np.sqrt(
                np.mean(
                    np.square(
                        waveform.astype(np.float64)
                    )
                )
            )
        )

        peak = float(np.max(np.abs(waveform)))

        if rms < MINIMUM_RMS:
            raise AudioInputError(
                "Audio is silent or contains insufficient signal."
            )

        return {
            "duration_seconds": duration,
            "rms_amplitude": rms,
            "peak_amplitude": peak,
        }

    def decode(self, audio_path):
        path = self.validate_path(audio_path)

        source_hash = self.calculate_hash(path)

        metadata = self.probe(path)

        waveform = self.decode_waveform(path)

        signal_metadata = self.validate_waveform(
            waveform
        )

        if self.calculate_hash(path) != source_hash:
            raise AudioInputError(
                "Source file changed during decoding."
            )

        metadata.update(
            {
                "filename": path.name,
                "file_extension": path.suffix.lower(),
                "file_size_bytes": path.stat().st_size,
                "source_sha256": source_hash,
                "sample_rate": SAMPLE_RATE,
                "channels": 1,
                "num_samples": len(waveform),
                "waveform_dtype": str(waveform.dtype),
                "decoder": "ffmpeg",
                "peak_normalized": False,
                **signal_metadata,
            }
        )

        return waveform, metadata