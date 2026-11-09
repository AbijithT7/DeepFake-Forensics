"""
Unit Tests verifying that whole-image ViTs are executed once per upload (Item 5).

Guarantees:
- With multiple usable faces (e.g. 4 faces), whole-image ViTs (Original ViT and Community ViT)
  are executed exactly ONCE each per upload.
- Whole-image scores are preserved and attached across all face predictions.
- Primary model (EfficientNet-B0) receives batched input for all usable face crops.
- Multi-face aggregation logic behaves consistently.
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock
import numpy as np
from PIL import Image

from src.image_detection.inference import DeepFakeInferenceEngine, FaceCropArtifact


class TestMultiFaceWholeImageViTs(unittest.TestCase):
    def setUp(self):
        self.engine = DeepFakeInferenceEngine(auto_load=False, load_router=False)
        self.engine.primary_model = MagicMock()
        # Mock batch forward pass output for 4 faces: (4, 2) logits
        import torch
        self.engine.primary_model.return_value = torch.tensor([
            [-2.0, 2.0],  # Face 1: Real
            [-2.0, 2.0],  # Face 2: Real
            [3.0, -3.0],  # Face 3: Fake
            [-2.0, 2.0],  # Face 4: Real
        ])
        self.engine.primary_model.eval = MagicMock()

        self.engine.secondary_model = MagicMock()
        self.engine.secondary_model.predict.return_value = {
            "label": "REAL",
            "score": 0.88,
            "probabilities": {"REAL": 0.88, "FAKE": 0.12},
            "loaded": True,
        }

        self.engine.community_vit_model = MagicMock()
        self.engine.community_vit_model.predict.return_value = {
            "label": "REAL",
            "score": 0.95,
            "probabilities": {"REAL": 0.95, "FAKE": 0.05},
            "loaded": True,
        }

    def test_four_usable_faces_call_vits_exactly_once(self):
        """With 4 usable faces, whole-image ViTs are invoked exactly once each."""
        dummy_crop = Image.new("RGB", (224, 224), "blue")
        dummy_full = Image.new("RGB", (600, 600), "white")
        bgr_crop = np.zeros((224, 224, 3), dtype=np.uint8)

        # 4 usable face artifacts
        artifacts = [
            FaceCropArtifact(1, (10, 10, 100, 100), bgr_crop, dummy_crop, (5, 5, 110, 110), 0.99, True),
            FaceCropArtifact(2, (150, 10, 100, 100), bgr_crop, dummy_crop, (145, 5, 110, 110), 0.99, True),
            FaceCropArtifact(3, (300, 10, 100, 100), bgr_crop, dummy_crop, (295, 5, 110, 110), 0.99, True),
            FaceCropArtifact(4, (450, 10, 100, 100), bgr_crop, dummy_crop, (445, 5, 110, 110), 0.99, True),
        ]
        self.engine.detect_and_crop_faces = MagicMock(return_value=artifacts)

        result = self.engine.predict_image(dummy_full, include_gradcam=False)

        # 1. ViTs called exactly once each for the entire upload
        self.assertEqual(self.engine.secondary_model.predict.call_count, 1)
        self.assertEqual(self.engine.community_vit_model.predict.call_count, 1)

        # 2. 4 predictions generated
        self.assertEqual(len(result.predictions), 4)

        # 3. Primary model called once with a batched tensor of shape (4, 3, 224, 224)
        self.assertEqual(self.engine.primary_model.call_count, 1)
        args, _ = self.engine.primary_model.call_args
        self.assertEqual(args[0].shape[0], 4)

        # 4. Multi-face behavior: Face 3 has high fake logit (prob_fake >= 0.90), triggering FAKE
        self.assertEqual(result.predictions[2].label, "FAKE")
        # Image-level verdict reflects the face manipulation
        self.assertEqual(result.final_prediction.label, "FAKE")

    def test_vits_scores_preserved_when_no_faces_detected(self):
        """When 0 faces are detected, whole-image ViTs run once and their scores are preserved."""
        dummy_full = Image.new("RGB", (400, 400), "green")
        self.engine.detect_and_crop_faces = MagicMock(return_value=[])

        result = self.engine.predict_image(dummy_full, include_gradcam=False)

        self.assertEqual(self.engine.secondary_model.predict.call_count, 1)
        self.assertEqual(self.engine.community_vit_model.predict.call_count, 1)
        self.assertEqual(result.faces_detected, 0)
        self.assertEqual(result.final_prediction.label, "INCONCLUSIVE")
        # Preserved available scores
        avail = result.final_prediction.available_scores
        self.assertIn("vit", avail)
        self.assertIn("community_vit", avail)
        self.assertAlmostEqual(avail["vit"], 0.12)
        self.assertAlmostEqual(avail["community_vit"], 0.05)


if __name__ == "__main__":
    unittest.main()
