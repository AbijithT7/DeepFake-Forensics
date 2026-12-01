import unittest
from unittest.mock import MagicMock
from PIL import Image

from src.image_detection.inference import DeepFakeInferenceEngine


class TestOptionalCompute(unittest.TestCase):
    def test_unified_engine_defaults(self):
        engine = DeepFakeInferenceEngine(auto_load=False)
        self.assertEqual(engine.active_engine, "unified_forensics")

    def test_gradcam_skipped_when_flag_false(self):
        engine = DeepFakeInferenceEngine(auto_load=False)
        engine.primary_model = MagicMock()
        img = Image.new("RGB", (60, 60), color="blue")
        result = engine.predict_image(img, include_gradcam=False)
        engine.primary_model.get_target_layer_for_gradcam.assert_not_called()
        for pred in result.predictions:
            self.assertIsNone(pred.gradcam_heatmap_base64)
            self.assertIsNone(pred.gradcam_overlay_base64)


if __name__ == "__main__":
    unittest.main()
