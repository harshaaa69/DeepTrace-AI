from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = ROOT / "datasets" / "raw" / "asvspoof" / "LA"

PROTOCOL_DIR = DATASET_DIR / "ASVspoof2019_LA_cm_protocols"

MANIFEST_DIR = ROOT / "datasets" / "manifests"

PROCESSED_DIR = ROOT / "datasets" / "processed" / "audio"

FEATURE_DIR = PROCESSED_DIR / "features"

MODEL_DIR = ROOT / "models" / "audio"

REPORT_DIR = ROOT / "reports" / "audio"

BEST_MODEL_PATH = MODEL_DIR / "mel_cnn_best.pth"

PROTOCOL_FILES = {
    "train": PROTOCOL_DIR / "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": PROTOCOL_DIR / "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": PROTOCOL_DIR / "ASVspoof2019.LA.cm.eval.trl.txt",
}

AUDIO_DIRECTORIES = {
    split: DATASET_DIR / f"ASVspoof2019_LA_{split}" / "flac"
    for split in ("train", "dev", "eval")
}

AUDIO_MANIFESTS = {
    split: MANIFEST_DIR / f"audio_{split}.csv"
    for split in ("train", "dev", "eval")
}

EXPECTED_COUNTS = {
    "train": {
        "bonafide": 2580,
        "spoof": 22800,
    },
    "dev": {
        "bonafide": 2548,
        "spoof": 22296,
    },
    "eval": {
        "bonafide": 7355,
        "spoof": 63882,
    },
}

SAMPLE_RATE = 16000
DURATION_SECONDS = 4
NUM_SAMPLES = SAMPLE_RATE * DURATION_SECONDS

N_MELS = 128
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160

F_MIN = 0
F_MAX = SAMPLE_RATE // 2

SEED = 42

CLASS_NAMES = {
    0: "Bonafide",
    1: "Spoof",
}

STRIDE_SECONDS = 2
STRIDE_SAMPLES = SAMPLE_RATE * STRIDE_SECONDS

SPECTROGRAM_FRAMES = 1 + NUM_SAMPLES // HOP_LENGTH

MEL_POWER = 2.0
LOG_EPSILON = 1e-10

INPUT_CHANNELS = 1
CONV_CHANNELS = (16, 32, 64, 128)
POOL_OUTPUT_SIZE = (4, 5)
CLASSIFIER_HIDDEN_SIZE = 128
DROPOUT = 0.3

BATCH_SIZE = 32
NUM_WORKERS = 0
EPOCHS = 25
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.0001
EARLY_STOPPING_PATIENCE = 6

FEATURE_MANIFESTS = {
    split: MANIFEST_DIR / f"audio_features_{split}.csv"
    for split in ("train", "dev", "eval")
}
