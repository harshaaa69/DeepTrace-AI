from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

MANIFEST_DIR = ROOT / "datasets" / "manifests"
PROCESSED_DIR = ROOT / "datasets" / "processed" / "video"
FEATURE_DIR = PROCESSED_DIR / "features"
SEQUENCE_DIR = PROCESSED_DIR / "sequences"

MODEL_DIR = ROOT / "models" / "video"
REPORT_DIR = ROOT / "reports" / "video"

IMAGE_MODEL_PATH = (
    ROOT / "models" / "image" / "efficientnet_b0_best.pth"
)

BEST_MODEL_PATH = MODEL_DIR / "efficientnet_b0_bilstm_best.pth"

SOURCE_MANIFESTS = {
    "train": MANIFEST_DIR / "faceforensics_train.csv",
    "val": MANIFEST_DIR / "faceforensics_val.csv",
    "test": MANIFEST_DIR / "faceforensics_test.csv",
}

SEQUENCE_MANIFESTS = {
    "train": MANIFEST_DIR / "video_sequence_train.csv",
    "val": MANIFEST_DIR / "video_sequence_val.csv",
    "test": MANIFEST_DIR / "video_sequence_test.csv",
}

SEQUENCE_LENGTH = 32
IMAGE_SIZE = 224
FEATURE_DIM = 1280

HIDDEN_SIZE = 128
NUM_LSTM_LAYERS = 2
DROPOUT = 0.3

BATCH_SIZE = 32
NUM_WORKERS = 0

EPOCHS = 30
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001
EARLY_STOPPING_PATIENCE = 7

SEED = 42

CLASS_NAMES = {
    0: "Real",
    1: "Fake",
}