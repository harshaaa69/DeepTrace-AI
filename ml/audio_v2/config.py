from ml.audio.config import (
    ROOT,
    AUDIO_MANIFESTS,
    SAMPLE_RATE,
    NUM_SAMPLES,
    STRIDE_SAMPLES,
    N_FFT,
    WIN_LENGTH,
    HOP_LENGTH,
    SPECTROGRAM_FRAMES,
    LOG_EPSILON,
    SEED,
)


MODEL_DIR = ROOT / "models" / "audio" / "v2"

REPORT_DIR = ROOT / "reports" / "audio" / "v2"

PROCESSED_DIR = (
    ROOT / "datasets" / "processed" / "audio" / "v2"
)

LFCC_FEATURE_DIR = PROCESSED_DIR / "lfcc"

LINEAR_FILTERS = 128

LFCC_COEFFICIENTS = 64

LFCC_F_MIN = 0.0

LFCC_F_MAX = SAMPLE_RATE / 2

LFCC_POWER = 2.0

ATTACKS = tuple(
    f"A{index:02d}"
    for index in range(1, 7)
)

DEVELOPMENT_SPLITS = ("train", "dev")

CLASS_NAMES = {
    0: "Bonafide",
    1: "Spoof",
}