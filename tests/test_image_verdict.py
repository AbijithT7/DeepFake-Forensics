"""Whole-image decisions through the upload engine, including degraded operation."""
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from src.image_detection.inference import (
    DeepFakeInferenceEngine, FaceCropArtifact, FacePrediction, assess_face, assess_whole_image,
    ensemble_face_result, aggregate_face_ensemble,
)
from src.image_detection.face_ensemble import FaceEnsemble, SCORE_KEYS


def detector_score(fake):
    return {"loaded": True, "label": "FAKE" if fake > 0.5 else "REAL",
            "score": max(fake, 1 - fake), "probabilities": {"FAKE": fake, "REAL": 1 - fake}}


class TestImageVerdict(unittest.TestCase):
    def setUp(self):
        self.image = Image.fromarray(np.tile(np.arange(96, dtype=np.uint8), (96, 1))).convert("RGB")
        with patch.dict("os.environ", {"VERDICT_ENGINE": "v4"}):
            self.engine = DeepFakeInferenceEngine(auto_load=False)
        self.engine.detect_and_crop_faces = Mock(return_value=[])
        self.engine.community_vit_model = Mock()

    def predict(self, fake, threshold=0.6):
        self.engine.community_vit_model.predict.return_value = {
            **detector_score(0.8), "authenticity": detector_score(fake),
        }
        return self.engine.predict_image(self.image, uncertainty_threshold=threshold).to_dict()

    def test_no_face_returns_before_every_classifier_and_router(self):
        for mode in ("face_ensemble", "v4", "v3", "legacy"):
            with self.subTest(mode=mode):
                self.engine.active_engine = mode
                self.engine.shadow_mode = True
                nets = [Mock() for _ in range(6)]
                (self.engine.primary_model, self.engine.secondary_model, self.engine.community_vit_model,
                 self.engine.sbi_model, self.engine.hybrid_srm_model, self.engine.image_type_router) = nets
                result = self.engine.predict_image(self.image, include_gradcam=True)
                self.assertEqual(result.final_prediction.label, "NO_FACE")
                self.assertEqual(result.message, "Face cannot be found.")
                self.assertEqual(result.predictions, [])
                self.assertIsNone(result.final_prediction.score)
                self.assertIsNone(result.shadow_routing)
                self.assertFalse(any(net.mock_calls for net in nets))

    def test_missing_and_nonfinite_image_scores_abstain(self):
        self.engine.community_vit_model = None
        self.engine.detect_and_crop_faces.return_value = [
            FaceCropArtifact(1, (0, 0, 96, 96), np.asarray(self.image), self.image, (0, 0, 96, 96), 0.99, True)
        ]
        result = self.engine.predict_image(self.image)
        self.assertEqual(result.final_prediction.reason, "image_classifier_unavailable")
        self.assertEqual(result.status, "inconclusive")
        result = assess_whole_image(self.image, [], detector_score(float("nan")), None, None, 0.6)
        self.assertEqual(result.label, "INCONCLUSIVE")
        self.assertIn("authenticity", result.unavailable_models)

    def test_opaque_background_hides_transparent_pixel_data(self):
        hidden = Image.new("RGBA", (64, 64), (12, 140, 84, 0))
        cv_img, decoded = self.engine.validate_and_read_image(hidden)
        self.assertEqual(decoded.getpixel((0, 0)), (255, 255, 255))
        self.assertTrue(np.all(cv_img == 255))
        self.image = hidden
        self.assertEqual(self.predict(0.99)["verdict_reason"], "no_face_detected")

    def test_image_classifier_gets_largest_usable_crop(self):
        def artifact(face_id, size, usable):
            crop = Image.new("RGB", (size, size))
            return FaceCropArtifact(face_id, (0, 0, size, size), np.array(crop), crop,
                                    (0, 0, size, size), 0.99, usable)

        small, rejected, large = artifact(1, 42, True), artifact(2, 90, False), artifact(3, 65, True)
        self.engine.detect_and_crop_faces.return_value = [small, rejected, large]
        result = self.predict(0.97)
        self.assertIs(self.engine.community_vit_model.predict.call_args.kwargs["face_crop"], large.crop_pil)
        self.assertEqual(result["final_prediction"]["authenticity"]["context_face_id"], 3)
        self.assertEqual(result["verdict"], "FAKE")

    def test_both_face_signals_must_come_from_the_same_region(self):
        scores = [(0.999, 0.01), (0.01, 0.999), (0.98, 0.99)]
        faces = []
        for i, (a, b) in enumerate(scores, start=1):
            eff, hybrid = detector_score(a), detector_score(b)
            label, score, reason = assess_face(eff, hybrid, 0.6)
            faces.append(FacePrediction(i, label, score, reason=reason, efficientnet=eff, hybrid_srm=hybrid))
        def decide(regions):
            return assess_whole_image(self.image, regions, detector_score(0.1), None, None, 0.6)
        self.assertEqual(decide(faces[:2]).label, "REAL")
        final = decide(faces)
        self.assertEqual(final.label, "FAKE")
        self.assertEqual(final.score, 0.98)
        self.assertEqual(set(final.triggering_models), {"efficientnet", "hybrid_srm"})

    def test_real_face_can_resolve_gan_evidence_without_clearing_other_fake_evidence(self):
        face = FacePrediction(1, "REAL", 0.99)
        raw = {**detector_score(0.90), "context_face_id": 1,
               "rvf10k_scores": {"photo": 0.06, "stylegan": 0.82}}
        def verdict(value, faces):
            return assess_whole_image(self.image, faces, value, None, None, 0.6)
        resolved = verdict(raw, [face])
        self.assertEqual(resolved.reason, "portrait_specialists_support_real")
        self.assertAlmostEqual(resolved.score, 1 - (0.90 - 0.82 + 0.88 * 0.01))
        self.assertEqual(resolved.available_scores["authenticity"], 0.90)
        other_manipulation = {**raw, "rvf10k_scores": {"photo": 0.06, "stylegan": 0.04}}
        self.assertEqual(verdict(other_manipulation, [face]).label, "FAKE")
        self.assertEqual(verdict(raw, [face, FacePrediction(2, "REAL", 0.99)]).label, "FAKE")


class TestFaceEnsemble(unittest.TestCase):
    def setUp(self):
        self.ensemble = FaceEnsemble(np.ones(len(SCORE_KEYS)) / len(SCORE_KEYS), 0.)
        self.neutral = {key: detector_score(0.5) for key in SCORE_KEYS}

    def test_each_score_changes_the_combined_decision(self):
        for key in SCORE_KEYS:
            for fake, expected in ((0.01, "REAL"), (0.99, "FAKE")):
                with self.subTest(key=key, fake=fake):
                    models = {**self.neutral, key: detector_score(fake)}
                    decision = ensemble_face_result(models, self.ensemble, 0.6)
                    self.assertEqual(decision["label"], expected)
                    self.assertEqual(ensemble_face_result(models, self.ensemble, 0.9)["label"], "INCONCLUSIVE")
        self.assertEqual(ensemble_face_result(self.neutral, self.ensemble, 0.5)["label"], "INCONCLUSIVE")

    def test_invalid_or_missing_inputs_abstain(self):
        for sbi in (None, detector_score(float("nan")), detector_score(1.01), {"loaded": False}):
            result = ensemble_face_result({**self.neutral, "sbi": sbi}, self.ensemble, 0.6)
            self.assertEqual(result["label"], "INCONCLUSIVE")
            self.assertIsNone(result["score"])
            self.assertEqual(result["unavailable_models"], ["sbi"])

    def test_portrait_corroboration_only_changes_the_stylegan_component(self):
        models = {**self.neutral, "efficientnet": detector_score(0.01), "hybrid_srm": detector_score(0.03)}
        head = {**detector_score(0.90), "rvf10k_scores": {"photo": 0.06, "stylegan": 0.82}}
        models.update(authenticity=head, portrait_context=head)
        decision = ensemble_face_result(models, self.ensemble, 0.6)
        for key in ("authenticity", "portrait_context"):
            self.assertEqual(decision["available_scores"][key], 0.90)
            self.assertAlmostEqual(decision["input_scores"][key], 0.90 - 0.82 + 0.03 * 0.88)
        models["hybrid_srm"] = detector_score(0.99)
        self.assertEqual(ensemble_face_result(models, self.ensemble, 0.6)["input_scores"]["authenticity"], 0.90)

    def test_each_face_must_pass_for_real_and_one_fake_flags_an_upload(self):
        real = FacePrediction(1, "REAL", 0.9)
        weak = FacePrediction(2, "REAL", 0.7)
        rejected = FacePrediction(3, "INCONCLUSIVE", None, quality_reason="face_too_small")
        fake = FacePrediction(4, "FAKE", 0.92)
        for faces, expected in (([weak, real], weak), ([real, rejected], rejected), ([rejected, real, fake], fake)):
            final = aggregate_face_ensemble(faces)
            self.assertEqual((final.label, final.score), (expected.label, expected.score))
            self.assertEqual(final.fusion["evidence_face_id"], expected.face_id)
