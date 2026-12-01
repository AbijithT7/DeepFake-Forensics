"""Unit tests for unified forensic verdict logic and degraded operation."""

import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from src.image_detection.face_ensemble import FaceEnsemble, SCORE_KEYS
from src.image_detection.inference import (
    DeepFakeInferenceEngine,
    FaceCropArtifact,
    FacePrediction,
    aggregate_face_ensemble,
    assess_whole_image,
    ensemble_face_result,
)


def detector_score(fake: float) -> dict:
    return {
        "status": "ok",
        "loaded": True,
        "label": "FAKE" if fake > 0.5 else "REAL",
        "score": round(max(fake, 1.0 - fake), 4),
        "fake_probability": fake,
        "probabilities": {"FAKE": fake, "REAL": 1.0 - fake},
    }


class TestUnifiedForensicVerdict(unittest.TestCase):
    def setUp(self):
        self.image = Image.fromarray(np.tile(np.arange(96, dtype=np.uint8), (96, 1))).convert("RGB")
        self.engine = DeepFakeInferenceEngine(auto_load=False)
        self.engine.detect_and_crop_faces = Mock(return_value=[])
        self.engine.community_vit_model = Mock()
        self.engine.primary_model = Mock()

    def test_no_face_returns_before_every_classifier(self):
        result = self.engine.predict_image(self.image, include_gradcam=True)
        self.assertEqual(result.final_prediction.label, "NO_FACE")
        self.assertEqual(result.message, "Face cannot be found.")
        self.assertEqual(result.predictions, [])
        self.assertIsNone(result.final_prediction.score)
        self.assertEqual(self.engine.community_vit_model.mock_calls, [])
        self.assertEqual(self.engine.primary_model.mock_calls, [])

    def test_missing_models_abstain_cleanly(self):
        self.engine.community_vit_model = None
        self.engine.primary_model = None
        self.engine.detect_and_crop_faces.return_value = [
            FaceCropArtifact(1, (0, 0, 96, 96), np.asarray(self.image), self.image, 0.99, True)
        ]
        result = self.engine.predict_image(self.image)
        self.assertEqual(result.final_prediction.label, "INCONCLUSIVE")
        self.assertEqual(result.final_prediction.reason, "forensic_models_unavailable")
        self.assertEqual(result.status, "inconclusive")

    def test_opaque_background_hides_transparent_pixel_data_and_flags_cutout(self):
        hidden = Image.new("RGBA", (64, 64), (12, 140, 84, 0))
        cv_img, decoded, is_cutout = self.engine._decode_image_internal(hidden)
        self.assertEqual(decoded.getpixel((0, 0)), (255, 255, 255))
        self.assertTrue(np.all(cv_img == 255))
        self.assertTrue(is_cutout)

    def test_rvf10k_stylegan_adjustment_with_efficientnet(self):
        head = {**detector_score(0.90), "rvf10k_scores": {"photo": 0.06, "stylegan": 0.82}}
        models = {
            "portrait_context": head,
            "authenticity": head,
            "community_vit": detector_score(0.05),
            "efficientnet": detector_score(0.03),
        }
        decision = ensemble_face_result(models, ensemble=None, threshold=0.6)
        self.assertEqual(decision["label"], "REAL")
        for key in ("authenticity", "portrait_context"):
            self.assertAlmostEqual(decision["input_scores"][key], 0.90 - 0.82 + 0.03 * 0.88, places=4)

        # If StyleGAN share is low, EfficientNet=0.03 does not suppress other fake evidence (e.g. diffusion)
        diffusion_head = {**detector_score(0.90), "rvf10k_scores": {"photo": 0.06, "stylegan": 0.04}}
        diff_decision = ensemble_face_result(
            {**models, "authenticity": diffusion_head, "portrait_context": diffusion_head},
            threshold=0.6,
        )
        self.assertEqual(diff_decision["label"], "FAKE")

    def test_cutout_evaluates_full_frame_authenticity(self):
        models = {
            "portrait_context": detector_score(0.02),
            "authenticity": detector_score(0.13),
            "community_vit": detector_score(0.01),
            "efficientnet": detector_score(0.01),
            "authenticity_full": detector_score(0.76),
            "community_vit_full": detector_score(0.01),
        }
        self.assertEqual(ensemble_face_result(models, threshold=0.6, is_cutout=False)["label"], "REAL")
        cutout_res = ensemble_face_result(models, threshold=0.6, is_cutout=True)
        self.assertEqual(cutout_res["label"], "FAKE")
        self.assertAlmostEqual(cutout_res["fake_score"], 0.76, places=4)

    def test_every_usable_face_must_pass_and_one_fake_flags_image(self):
        real = FacePrediction(1, "REAL", 0.9)
        weak = FacePrediction(2, "REAL", 0.7)
        rejected = FacePrediction(3, "INCONCLUSIVE", None, quality_reason="face_too_small")
        fake = FacePrediction(4, "FAKE", 0.92)
        uncertain = FacePrediction(5, "INCONCLUSIVE", None, reason="uncertain_face_score")
        for faces, expected in (
            ([weak, real], weak),
            ([real, rejected], real),
            ([real, uncertain], uncertain),
            ([rejected, real, fake], fake),
        ):
            final = assess_whole_image(faces)
            self.assertEqual((final.label, final.score), (expected.label, expected.score))
            self.assertEqual(final.fusion["evidence_face_id"], expected.face_id)

    def test_face_ensemble_linear_head_loads_and_scores(self):
        ens = FaceEnsemble(np.ones(len(SCORE_KEYS)) / len(SCORE_KEYS), 0.0)
        neutral = {k: 0.5 for k in SCORE_KEYS}
        self.assertAlmostEqual(ens.predict_fake(neutral), 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
