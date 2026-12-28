"""Every setting of the study. The paper and README quote these values."""
import math
from pathlib import Path

# ---- data ----
HF_REPO = "yerevann/coco-karpathy"
HF_REVISION = "448fdb1bc7b2d09e46881c4541a14d796a3d41e8"
HF_FILE = "data/{split}-00000-of-00001.parquet"
PHOTO_URL = "https://s3.amazonaws.com/images.cocodataset.org/{folder}/{name}"
SPLIT_SEED = 2014
SIZES = {"train": 12_000, "val": 1_000, "test": 5_000}
TINY_SIZES = {"train": 300, "val": 50, "test": 50}
MIN_WORD_COUNT = 5
MAX_WORDS = 20

# ---- frozen encoders ----
XCEPTION_SIZE = 299
GRID = 10
XCEPTION_DIM = 2048
PCA_DIM = 256
PCA_PHOTOS = 1_000  # training photos used to fit the PCA (100 cells each)
YOLO_WEIGHTS_URL = ("https://github.com/AlexeyAB/darknet/releases/download/"
                    "darknet_yolo_v3_optimal/yolov4.weights")
YOLO_CFG_URL = ("https://github.com/AlexeyAB/darknet/releases/download/"
                "darknet_yolo_v3_optimal/yolov4.cfg")
YOLO_WEIGHTS_SHA256 = "e8a4f6c62188738d86dc6898d82724ec0964d0eb9d2ae0f0a9d53d65d108d562"
YOLO_CFG_SHA256 = "1e7e576bfe99d5803c41ecef850c36469b167c1a07bb373ddbdcc8253bf02197"
YOLO_SIZE = 416
YOLO_CONFIDENCE = 0.25
YOLO_NMS = 0.45
MAX_OBJECTS = 10
NUM_CLASSES = 80
OBJECT_DIM = 6  # centre x, centre y, width, height, confidence, class id

# ---- model ----
VERSIONS = ("plain", "fft", "full")
DIM = 256
HIDDEN = 512
KEEP_RATIO = 0.25
DROPOUT = 0.3

# ---- training ----
SEEDS = (0, 1, 2)
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
CLIP_NORM = 5.0
BEAM_WIDTH = 3

# ---- report ----
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 2014

# ---- follow-up study, chosen after the first study's test scores were known ----
FOLLOWUP_KEEP = (0.5, 0.7, 1.0)

CACHE = Path("cache")


def kept_frequencies(keep_ratio: float) -> int:
    """How many frequencies survive along each side of the grid (0.25 -> 3 of 10)."""
    if not 0 < keep_ratio <= 1:
        raise ValueError("keep ratio must be in (0, 1]")
    return math.ceil(keep_ratio * GRID - 1e-9)
