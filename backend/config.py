import json
import os
from pathlib import Path

DEFAULT_MODEL = Path(__file__).parent / "models" / "best.onnx"
COLAB_MODEL = DEFAULT_MODEL.parents[2] / "back" / "models" / "best.onnx"
MODEL_PATH = Path(os.getenv(
    "RPS_MODEL_PATH", DEFAULT_MODEL if DEFAULT_MODEL.is_file() else COLAB_MODEL,
))
THRESHOLD = float(os.getenv("RPS_CONFIDENCE", "0.55"))
if not 0.01 <= THRESHOLD <= 1:
    raise ValueError("RPS_CONFIDENCE must be between 0.01 and 1")
GESTURE_MAP = json.loads(os.getenv("RPS_GESTURE_MAP", "{}"))
MAX_IMAGE_BYTES = 8 * 1024 * 1024
GESTURES = ("rock", "paper", "scissors")
FINGER_LABELS = ("엄지", "검지", "중지", "약지", "소지")
DETECTION_THRESHOLD = min(0.25, THRESHOLD)
KEYPOINT_THRESHOLD = 0.5
