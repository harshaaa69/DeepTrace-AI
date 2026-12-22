import hashlib
import subprocess
import tempfile
import time

from pathlib import Path

import numpy as np
import soundfile as sf

from ml.audio_v2.decoder import (
    AudioDecoder,
    AudioInputError,
)

from ml.audio_v2.config import SAMPLE_RATE


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def convert(source, destination):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-i",
            str(source),
            str(destination),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )


def main():
    started = time.perf_counter()

    decoder = AudioDecoder()

    original_rate = 44100
    duration = 5

    timestamps = (
        np.arange(original_rate * duration)
        / original_rate
    )

    left = 0.3 * np.sin(
        2 * np.pi * 440 * timestamps
    )

    right = 0.2 * np.sin(
        2 * np.pi * 660 * timestamps
    )

    stereo = np.column_stack(
        [left, right]
    ).astype(np.float32)

    verified_formats = 0
    rejected_inputs = 0

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)

        source = root / "sample.wav"

        sf.write(
            source,
            stereo,
            original_rate,
            subtype="PCM_16",
        )

        paths = [source]

        for extension in (
            "mp3",
            "flac",
            "m4a",
            "aac",
            "ogg",
        ):
            destination = (
                root / f"sample.{extension}"
            )

            convert(source, destination)

            paths.append(destination)

        for path in paths:
            original_hash = file_hash(path)

            waveform, metadata = decoder.decode(path)

            require(
                waveform.ndim == 1,
                "Expected mono waveform.",
            )

            require(
                waveform.dtype == np.float32,
                "Unexpected waveform dtype.",
            )

            require(
                np.isfinite(waveform).all(),
                "Non-finite decoded samples.",
            )

            require(
                metadata["sample_rate"] == SAMPLE_RATE,
                "Sample rate mismatch.",
            )

            require(
                metadata["original_channels"] == 2,
                "Original channel count mismatch.",
            )

            require(
                metadata["channels"] == 1,
                "Mono conversion failed.",
            )

            require(
                abs(
                    metadata["duration_seconds"]
                    - duration
                ) <= 0.15,
                "Decoded duration mismatch.",
            )

            require(
                metadata["source_sha256"]
                == original_hash
                == file_hash(path),
                "Source file integrity mismatch.",
            )

            require(
                not metadata["peak_normalized"],
                "Unexpected peak normalization.",
            )

            verified_formats += 1

            print(
                f"{path.suffix.upper():6s} | "
                f"{len(waveform):,} samples | "
                f"{metadata['duration_seconds']:.4f}s | "
                "PASSED"
            )

        native_path = root / "native.flac"

        native_waveform = (
            0.25 * np.sin(
                2 * np.pi * 440
                * np.arange(SAMPLE_RATE * 2)
                / SAMPLE_RATE
            )
        ).astype(np.float32)

        sf.write(
            native_path,
            native_waveform,
            SAMPLE_RATE,
            subtype="PCM_16",
        )

        reference, _ = sf.read(
            native_path,
            dtype="float32",
        )

        decoded, _ = decoder.decode(native_path)

        require(
            np.array_equal(reference, decoded),
            "Native FLAC decoding differs from SoundFile.",
        )

        maximum_difference = float(
            np.max(
                np.abs(reference - decoded)
            )
        )

        silent = root / "silent.wav"

        sf.write(
            silent,
            np.zeros(SAMPLE_RATE * 2),
            SAMPLE_RATE,
        )

        short = root / "short.wav"

        sf.write(
            short,
            native_waveform[:SAMPLE_RATE // 2],
            SAMPLE_RATE,
        )

        empty = root / "empty.wav"
        empty.touch()

        corrupted = root / "corrupted.wav"
        corrupted.write_bytes(b"invalid audio content")

        unsupported = root / "unsupported.txt"
        unsupported.write_text("not an audio file")

        oversized = root / "oversized.wav"

        with oversized.open("wb") as file:
            file.truncate(101 * 1024 * 1024)

        long_audio = root / "long.wav"

        sf.write(
            long_audio,
            np.zeros(
                SAMPLE_RATE * 301,
                dtype=np.float32,
            ),
            SAMPLE_RATE,
        )

        invalid_paths = [
            root / "missing.wav",
            silent,
            short,
            empty,
            corrupted,
            unsupported,
            oversized,
            long_audio,
        ]

        for path in invalid_paths:
            try:
                decoder.decode(path)

            except AudioInputError as error:
                rejected_inputs += 1

                print(
                    f"{path.name}: REJECTED | {error}"
                )

            else:
                raise RuntimeError(
                    f"Invalid input accepted: {path.name}"
                )

    print("=" * 76)
    print("DeepTrace AI - Audio V2 Decoder Verification")
    print("=" * 76)
    print(f"Verified Formats: {verified_formats}")
    print(f"Rejected Invalid Inputs: {rejected_inputs}")
    print(f"Target Sample Rate: {SAMPLE_RATE}")
    print("Target Channels: 1")
    print("Waveform Type: float32")
    print(
        f"Native FLAC Maximum Difference: "
        f"{maximum_difference:.12f}"
    )
    print("Source File Integrity: VERIFIED")
    print("Peak Normalization: Disabled")
    print("Dataset Required: False")
    print("Model Predictions Generated: False")
    print(
        f"Duration: "
        f"{time.perf_counter() - started:.3f}s"
    )
    print("Audio Decoder Verification: PASSED")


if __name__ == "__main__":
    main()