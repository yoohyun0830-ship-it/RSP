import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import app


class ApiTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.enterContext(patch("backend.main.MODEL_PATH", Path(temp) / "missing.onnx"))
        self.client = self.enterContext(TestClient(app))

    def test_missing_model_leaves_server_running(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok", "model_status": "missing"})
        self.assertTrue(self.client.get("/model/info").json()["mock_available"])
        self.assertEqual(self.client.post("/predict").status_code, 503)

    def test_mock_contract_for_all_moves_and_misses(self):
        for gesture, count in [("rock", 0), ("scissors", 2), ("paper", 5), ("none", 0)]:
            with self.subTest(gesture=gesture):
                response = self.client.post("/predict", data={"mock": "true", "mock_gesture": gesture})
                self.assertEqual(response.status_code, 200)
                data = response.json()
                self.assertEqual(set(data), {"detected", "gesture", "fingers", "finger_count",
                                             "confidence", "keypoints", "bbox", "inference_ms"})
                self.assertEqual(data["finger_count"], count)
                self.assertEqual(sum(data["fingers"]), count)
                self.assertEqual(data["detected"], gesture != "none")
                self.assertEqual(data["gesture"], gesture if gesture != "none" else None)

    def test_mock_uses_uploaded_dimensions(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", image)
        self.assertTrue(ok)
        response = self.client.post("/predict", data={"mock": "true"},
                                    files={"file": ("frame.png", encoded.tobytes(), "image/png")})
        self.assertEqual(response.status_code, 200)
        np.testing.assert_allclose(response.json()["bbox"], [58, 24, 142, 78])

    def test_invalid_image(self):
        response = self.client.post("/predict", data={"mock": "true"},
                                    files={"file": ("invalid.png", b"bad", "image/png")})
        self.assertEqual(response.status_code, 415)

    def test_cors(self):
        response = self.client.options("/predict", headers={
            "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
        })
        self.assertEqual(response.headers["Access-Control-Allow-Origin"], "http://localhost:5173")

