import os
import unittest
from unittest.mock import MagicMock, patch
from PIL import Image

from src.image_detection.inference import DeepFakeInferenceEngine


class TestOptionalCompute(unittest.TestCase):
    def test_shadow_mode_off_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            engine = DeepFakeInferenceEngine(auto_load=False)
            self.assertFalse(engine.shadow_mode)
            self.assertFalse(engine.load_router)

    def test_shadow_mode_enabled_via_env(self):
        with patch.dict(os.environ, {"ENABLE_SHADOW_ROUTER": "1"}):
            engine = DeepFakeInferenceEngine(auto_load=False)
            self.assertTrue(engine.shadow_mode)
            self.assertTrue(engine.load_router)

    def test_shadow_mode_enabled_via_shadow_mode_env(self):
        with patch.dict(os.environ, {"SHADOW_MODE": "true"}):
            engine = DeepFakeInferenceEngine(auto_load=False)
            self.assertTrue(engine.shadow_mode)
            self.assertTrue(engine.load_router)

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
