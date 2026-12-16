import subprocess
import tempfile
from pathlib import Path

import cv2
import librosa
import numpy as np
import soundfile as sf
from PIL import Image


def verify_image(directory):
    image_path = directory / "sample.png"

    image = np.random.randint(
        0, 256, (224, 224, 3), dtype=np.uint8
    )

    Image.fromarray(image).save(image_path)

    decoded_image = cv2.imread(str(image_path))

    assert decoded_image is not None
    assert decoded_image.shape == (224, 224, 3)

    print(f"Image Shape: {decoded_image.shape}")
    print("Image Processing: PASSED")


def verify_video(directory):
    video_path = directory / "sample.mp4"

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=224x224:rate=10",
            "-t",
            "2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(video_path),
        ],
        check=True,
        capture_output=True,
    )

    capture = cv2.VideoCapture(str(video_path))

    try:
        assert capture.isOpened()

        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = 0

        while True:
            success, frame = capture.read()

            if not success:
                break

            assert frame.shape == (224, 224, 3)
            frame_count += 1

        assert frame_count > 0

        print(f"Video FPS: {fps}")
        print(f"Decoded Frames: {frame_count}")
        print("Video Processing: PASSED")

    finally:
        capture.release()


def verify_audio(directory):
    audio_path = directory / "sample.wav"

    sample_rate = 16000
    duration = 2

    time = np.arange(sample_rate * duration) / sample_rate

    signal = 0.5 * np.sin(2 * np.pi * 440 * time)

    sf.write(audio_path, signal, sample_rate)

    audio, sr = librosa.load(
        audio_path,
        sr=sample_rate,
        mono=True,
    )

    mel_spectrogram = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=1024,
        hop_length=256,
        n_mels=128,
    )

    mel_db = librosa.power_to_db(
        mel_spectrogram,
        ref=np.max,
    )

    assert sr == sample_rate
    assert mel_db.shape[0] == 128
    assert np.isfinite(mel_db).all()

    print(f"Audio Sample Rate: {sr}")
    print(f"Audio Duration: {len(audio) / sr:.2f} seconds")
    print(f"Mel-Spectrogram Shape: {mel_db.shape}")
    print("Audio Processing: PASSED")


def main():
    print("DeepTrace AI - Media Processing Verification")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as temp_directory:
        directory = Path(temp_directory)

        verify_image(directory)
        print("-" * 60)

        verify_video(directory)
        print("-" * 60)

        verify_audio(directory)

    print("=" * 60)
    print("Media Processing Verification: PASSED")


if __name__ == "__main__":
    main()