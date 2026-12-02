import ast
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort

from ..config import GESTURE_MAP, GESTURES


def prediction(gesture=None, fingers=(), confidence=0, keypoints=(), bbox=(), ms=0):
    return {
        "detected": gesture is not None,
        "gesture": gesture,
        "fingers": list(fingers),
        "finger_count": sum(fingers),
        "confidence": round(float(confidence), 4),
        "keypoints": list(keypoints),
        "bbox": list(bbox),
        "inference_ms": round(ms, 3),
    }


def mock_prediction(gesture, width, height):
    if gesture == "none":
        return prediction(ms=4.2)
    fingers = {"rock": (0, 0, 0, 0, 0), "paper": (1, 1, 1, 1, 1),
               "scissors": (0, 1, 1, 0, 0)}[gesture]
    points = [(width * x, height * y) for x, y in
              [(0.49, 0.70), (0.35, 0.52), (0.42, 0.35), (0.50, 0.30),
               (0.57, 0.36), (0.64, 0.44)]]
    return prediction(gesture, fingers, 0.97, points,
                      (0.29 * width, 0.24 * height, 0.71 * width, 0.78 * height), 4.2)


class HandModel:
    """Decode fixed-size Ultralytics raw pose exports with channels first."""

    def __init__(self, path):
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        meta = self.session.get_modelmeta().custom_metadata_map
        if meta.get("task") != "pose" or len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected an Ultralytics pose export with one input and one output")
        args = ast.literal_eval(meta.get("args", "{}"))
        if args.get("nms") or meta.get("end2end", "false").lower() == "true":
            raise ValueError("Expected raw pose output without embedded NMS or end-to-end decoding")
        names = ast.literal_eval(meta["names"])
        self.names = dict(enumerate(names)) if isinstance(names, list) else {
            int(index): label for index, label in names.items()
        }
        if not self.names or set(self.names) != set(range(len(self.names))):
            raise ValueError("Expected contiguous model class indices starting at zero")
        self.point_count, self.point_dims = ast.literal_eval(meta["kpt_shape"])
        self.channels = 4 + len(self.names) + self.point_count * self.point_dims
        self.input, self.output = inputs[0], outputs[0]
        shape = self.input.shape
        if (len(shape) != 4 or shape[:2] != [1, 3] or self.input.type != "tensor(float)"
                or any(not isinstance(size, int) or size <= 0 for size in shape[2:])):
            raise ValueError("Expected a fixed FP32 input shaped [1, 3, H, W]")
        if (self.point_count < 1 or self.point_dims not in (2, 3)
                or len(self.output.shape) != 3 or self.output.shape[:2] != [1, self.channels]
                or self.output.type != "tensor(float)"):
            raise ValueError("Expected raw pose output [1, 4 + classes + keypoint values, anchors]")
        self.height, self.width = shape[2:]
        self.lock = Lock()

    def info(self):
        return {
            "inputs": [{"name": self.input.name, "shape": self.input.shape, "type": self.input.type}],
            "outputs": [{"name": self.output.name, "shape": self.output.shape, "type": self.output.type}],
            "classes": self.names,
            "keypoint_shape": [self.point_count, self.point_dims],
        }

    def predict(self, image):
        height, width = image.shape[:2]
        scale = min(self.width / width, self.height / height)
        resized_width, resized_height = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (self.width - resized_width) // 2, (self.height - resized_height) // 2
        resized = cv2.resize(image, (resized_width, resized_height))
        padded = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        padded[top:top + resized_height, left:left + resized_width] = resized
        tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        with self.lock:
            start = perf_counter()
            raw, = self.session.run([self.output.name], {self.input.name: tensor})
            ms = (perf_counter() - start) * 1000
        rows = raw[0].T
        scores = rows[:, 4:4 + len(self.names)]
        # For a single-hand game the highest-scoring candidate is also the first NMS selection.
        if not len(rows):
            return prediction(ms=ms)
        if not np.isfinite(rows).all():
            raise ValueError("Non-finite pose model output")
        candidate, cls = np.unravel_index(scores.argmax(), scores.shape)
        confidence = scores[candidate, cls]
        if confidence < 0.01:
            return prediction(ms=ms)
        if confidence > 1:
            raise ValueError("Expected pose class probabilities between zero and one")
        row = rows[candidate]
        scale_x, scale_y = resized_width / width, resized_height / height

        def restore(x, y):
            return [float(np.clip((x - left) / scale_x, 0, width)),
                    float(np.clip((y - top) / scale_y, 0, height))]

        x, y, w, h = row[:4]
        bbox = restore(x - w / 2, y - h / 2) + restore(x + w / 2, y + h / 2)
        points = row[4 + len(self.names):].reshape(self.point_count, self.point_dims)
        keypoints = [restore(*point[:2]) + point[2:].tolist() for point in points]
        label = str(self.names[cls])
        aliases = {"가위": "scissors", "바위": "rock", "보": "paper"}
        normalized = label.strip().lower()
        gesture = GESTURE_MAP.get(label, aliases.get(normalized, normalized))
        return prediction(gesture if gesture in GESTURES else label, confidence=confidence,
                          keypoints=keypoints, bbox=bbox, ms=ms)

