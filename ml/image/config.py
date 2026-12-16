from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

MANIFEST_DIR = ROOT / "datasets" / "manifests"
MODEL_DIR = ROOT / "models" / "image"
REPORT_DIR = ROOT / "reports" / "image"

TRAIN_MANIFEST = MANIFEST_DIR / "image_train.csv"
VAL_MANIFEST = MANIFEST_DIR / "image_val.csv"
TEST_MANIFEST = MANIFEST_DIR / "image_test.csv"

BEST_MODEL_PATH = MODEL_DIR / "efficientnet_b0_best.pth"

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0

EPOCHS = 15
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001
EARLY_STOPPING_PATIENCE = 5

SEED = 42

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

CLASS_NAMES = {
    0: "Real",
    1: "Fake",
}