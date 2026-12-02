import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from backend.services.inference import HandModel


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

