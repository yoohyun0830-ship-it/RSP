import json
import os
from pathlib import Path

MODEL_PATH = Path(os.getenv("RPS_MODEL_PATH", Path(__file__).parent / "models" / "best.onnx"))
THRESHOLD = float(os.getenv("RPS_CONFIDENCE", "0.55"))
if not 0.01 <= THRESHOLD <= 1:
    raise ValueError("RPS_CONFIDENCE must be between 0.01 and 1")
GESTURE_MAP = json.loads(os.getenv("RPS_GESTURE_MAP", "{}"))
MAX_IMAGE_BYTES = 8 * 1024 * 1024
GESTURES = ("rock", "paper", "scissors")
FINGER_LABELS = ("엄지", "검지", "중지", "약지", "소지")
