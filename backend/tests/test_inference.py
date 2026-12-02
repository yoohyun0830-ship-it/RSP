import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from backend.services.inference import HAND_KEYPOINTS, HandModel


class InferenceTests(unittest.TestCase):
    def test_pose_tensor_decoding_and_letterbox_restore(self):
        session = Mock()
        session.get_inputs.return_value = [SimpleNamespace(name="image", shape=[1, 3, 64, 64], type="tensor(float)")]
        session.get_outputs.return_value = [SimpleNamespace(name="pose", shape=[1, 13, 2], type="tensor(float)")]
        session.get_modelmeta.return_value.custom_metadata_map = {
            "task": "pose", "names": "{0: '바위', 1: 'paper', 2: 'scissors'}", "kpt_shape": "[2, 3]",
        }
        session.run.return_value = [np.array([
            [32, 32, 32, 16, .95, .02, .03, 16, 24, .9, 48, 40, .8],
            [32, 32, 32, 16, .05, .02, .03, 16, 24, .9, 48, 40, .8],
        ], dtype=np.float32).T[None]]
        with patch("backend.services.inference.ort.InferenceSession", return_value=session):
            model = HandModel("fixture.onnx")
        image = np.zeros((40, 80, 3), dtype=np.uint8)
        image[:] = (10, 20, 30)
        result = model.predict(image)
        self.assertEqual(result["gesture"], "rock")
        self.assertEqual(result["confidence"], .95)
        np.testing.assert_allclose(result["bbox"], [20, 10, 60, 30])
        np.testing.assert_allclose(result["keypoints"], [[20, 10, .9], [60, 30, .8]])
        tensor = session.run.call_args.args[1]["image"]
        self.assertEqual(tensor.shape, (1, 3, 64, 64))
        np.testing.assert_allclose(tensor[0, :, 0, 0], [114 / 255] * 3)
        np.testing.assert_allclose(tensor[0, :, 32, 32], [30 / 255, 20 / 255, 10 / 255])

    def test_detect_export_is_rejected(self):
        session = Mock()
        session.get_modelmeta.return_value.custom_metadata_map = {"task": "detect"}
        with patch("backend.services.inference.ort.InferenceSession", return_value=session):
            with self.assertRaisesRegex(ValueError, "pose export"):
                HandModel("detect.onnx")

    def test_single_hand_class_uses_joint_classifier_and_checks_visibility(self):
        session = Mock()
        session.get_inputs.return_value = [
            SimpleNamespace(name="images", shape=[1, 3, 640, 640], type="tensor(float)"),
        ]
        session.get_outputs.return_value = [
            SimpleNamespace(name="output0", shape=[1, 68, 1], type="tensor(float)"),
        ]
        session.get_modelmeta.return_value.custom_metadata_map = {
            "task": "pose", "names": "{0: 'hand'}", "kpt_shape": "[21, 3]",
            "kpt_names": repr({0: list(HAND_KEYPOINTS)}),
        }
        raw = np.array([320, 320, 320, 160, .9] + [320, 320, .9] * 21, dtype=np.float32)
        session.run.return_value = [raw.reshape(1, 68, 1)]
        with patch("backend.services.inference.ort.InferenceSession", return_value=session):
            model = HandModel("fixture.onnx")
        image = np.zeros((240, 480, 3), np.uint8)
        with patch("backend.services.inference.classify_gesture", return_value=("scissors", [0, 1, 1, 0, 0])) as classify:
            result = model.predict(image)
            self.assertEqual(result["gesture"], "scissors")
            self.assertEqual(result["finger_count"], 2)
            self.assertEqual(result["keypoints"], [[240, 120]] * 21)
            np.testing.assert_allclose(result["bbox"], [120, 60, 360, 180])
            classify.assert_called_once_with(result["keypoints"])
            raw[7] = .49
            result = model.predict(image)
            self.assertTrue(result["detected"])
            self.assertEqual(result["gesture"], "unknown")
            self.assertEqual(result["fingers"], [])
            self.assertEqual(classify.call_count, 1)
            raw[4] = .1
            self.assertFalse(model.predict(image)["detected"])

