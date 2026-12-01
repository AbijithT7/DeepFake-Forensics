"""
API Integration Tests for DeepFake Forensics FastAPI Backend.

Verifies:
1. GET /health endpoint (backend and model loading status).
2. GET /models/info endpoint (metadata and specifications).
3. POST /predict/image with valid real image (REAL).
4. POST /predict/image with valid AI-generated fake image (FAKE).
5. POST /predict/image with no-face image (status INCONCLUSIVE).
6. POST /predict/image with multiple-face image (separate per-face analysis).
7. POST /predict/image with invalid file formats (.pdf).
8. POST /predict/image with corrupted bytes (HTTP 400).
9. POST /predict/image with empty file (HTTP 400).
10. POST /predict/image with custom uncertainty threshold.
11. GET / and /static frontend assets serving.
12. POST /predict/image with Grad-CAM payload generation.
"""

from __future__ import annotations

import io
import re
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from src.api.app import app


class TestBackendAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os
        cls._orig_shadow = os.environ.get("ENABLE_SHADOW_ROUTER")
        os.environ["ENABLE_SHADOW_ROUTER"] = "1"
        cls.client_cm = TestClient(app)
        cls.client = cls.client_cm.__enter__()

        cls.real_image_path = PROJECT_ROOT / "tests" / "sample_image_real.jpg"
        cls.fake_image_path = PROJECT_ROOT / "tests" / "sample_image_fake.jpg"
        cls.noface_image_path = PROJECT_ROOT / "tests" / "sample_landscape_noface.jpg"
        cls.multiface_image_path = PROJECT_ROOT / "tests" / "sample_multiple_faces.jpg"

    @classmethod
    def tearDownClass(cls):
        import os
        cls.client_cm.__exit__(None, None, None)
        if cls._orig_shadow is not None:
            os.environ["ENABLE_SHADOW_ROUTER"] = cls._orig_shadow
        else:
            os.environ.pop("ENABLE_SHADOW_ROUTER", None)

    def test_01_health_endpoint(self):
        """Test GET /health returns operational status and model readiness."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["active_verdict_engine"], "unified_forensics")
        self.assertTrue(data["primary_model_loaded"])
        self.assertTrue(data["community_vit_loaded"])
        self.assertTrue(data["authenticity_loaded"])
        self.assertTrue(data["portrait_context_loaded"])
        self.assertEqual(data["primary_model"], "EfficientNet-B0")
        self.assertIn("SCRFD", data["face_detector"])
        self.assertIn("device", data)
        self.assertIn("cuda_available", data)

    def test_02_models_info_endpoint(self):
        """Test GET /models/info returns detailed model specifications."""
        response = self.client.get("/models/info")
        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["active_verdict_engine"], "unified_forensics")
        self.assertEqual(data["default_model"], "unified_forensics")
        self.assertEqual(
            data["decision_rule"]["inputs"],
            ["portrait_context", "authenticity", "community_vit", "efficientnet"],
        )
        self.assertEqual(data["authenticity_model"]["status"], "loaded")
        self.assertEqual(data["portrait_context_model"]["status"], "loaded")
        self.assertEqual(data["community_vit_model"]["status"], "loaded")
        self.assertEqual(data["primary_model"]["name"], "EfficientNet-B0")
        self.assertEqual(data["primary_model"]["classes"], ["FAKE", "REAL"])
        self.assertEqual(data["primary_model"]["score_type"], "uncalibrated_model_score")

    def test_03_predict_real_image(self):
        """Test POST /predict/image with a valid real sample."""
        with open(self.real_image_path, "rb") as f:
            response = self.client.post(
                "/predict/image",
                files={"file": ("real_face.jpg", f, "image/jpeg")},
            )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertGreaterEqual(data["faces_detected"], 1)
        self.assertEqual(data["verdict"], "REAL")
        self.assertEqual(data["final_prediction"]["prediction_scope"], "image")

        pred = data["predictions"][0]
        self.assertEqual(pred["face_id"], 1)
        self.assertEqual(pred["label"], "REAL")
        self.assertGreaterEqual(pred["score"], 0.60)
        self.assertEqual(pred["score_type"], "uncalibrated_model_score")
        self.assertEqual(pred["efficientnet"]["label"], "REAL")
        self.assertIsNotNone(pred["box"])

    def test_04_predict_fake_image(self):
        """Test POST /predict/image with a valid fake sample."""
        with open(self.fake_image_path, "rb") as f:
            response = self.client.post(
                "/predict/image",
                files={"file": ("fake_face.jpg", f, "image/jpeg")},
            )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertGreaterEqual(data["faces_detected"], 1)
        self.assertEqual(data["verdict"], "FAKE")
        pred = data["predictions"][0]
        self.assertEqual(pred["label"], "FAKE")
        self.assertEqual(pred["probabilities"]["FAKE"], data["final_prediction"]["score"])
        self.assertEqual(pred["score_type"], "uncalibrated_model_score")

    def test_04b_predict_website_trump_samples(self):
        """Verify website demo samples classify real-sample.jpg as REAL and fake-sample.png as FAKE."""
        assets_dir = PROJECT_ROOT / "frontend" / "src" / "assets"
        for filename, expected_label in (("real-sample.jpg", "REAL"), ("fake-sample.png", "FAKE")):
            with self.subTest(sample=filename):
                with open(assets_dir / filename, "rb") as f:
                    response = self.client.post(
                        "/predict/image",
                        files={"file": (filename, f, "image/png" if filename.endswith(".png") else "image/jpeg")},
                    )
                self.assertEqual(response.status_code, 200)
                data = response.json()
                self.assertEqual(data["verdict"], expected_label)
                self.assertEqual(data["predictions"][0]["label"], expected_label)

    def test_05_predict_no_face_image(self):
        """Test POST /predict/image on a landscape with no faces returns NO_FACE."""
        with open(self.noface_image_path, "rb") as f:
            response = self.client.post(
                "/predict/image",
                files={"file": ("landscape.jpg", f, "image/jpeg")},
            )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["faces_detected"], 0)
        self.assertEqual(data["status"], "no_face_detected")
        self.assertEqual(data["message"], "Face cannot be found.")
        self.assertEqual(data["verdict"], "NO_FACE")
        self.assertEqual(data["verdict_reason"], "no_face_detected")
        self.assertEqual(data["predictions"], [])
        self.assertIsNone(data["final_prediction"]["score"])
        self.assertEqual(data["available_scores"], {})

    def test_06_predict_multiple_faces(self):
        """Test POST /predict/image on multi-face image analyzes each face."""
        with open(self.multiface_image_path, "rb") as f:
            response = self.client.post(
                "/predict/image",
                files={"file": ("two_faces.jpg", f, "image/jpeg")},
            )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["faces_detected"], 2)
        self.assertEqual(len(data["predictions"]), 2)

        p1, p2 = data["predictions"][0], data["predictions"][1]
        self.assertEqual(p1["face_id"], 1)
        self.assertEqual(p2["face_id"], 2)
        self.assertNotEqual(p1["box"], p2["box"])

    def test_07_invalid_file_extension(self):
        """Test POST /predict/image rejects unsupported extensions."""
        response = self.client.post(
            "/predict/image",
            files={"file": ("document.pdf", b"%PDF-1.4...", "application/pdf")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Unsupported file format", response.json()["detail"])

    def test_08_corrupt_image_bytes(self):
        """Test POST /predict/image returns HTTP 400 for unreadable image bytes."""
        response = self.client.post(
            "/predict/image",
            files={"file": ("corrupt.jpg", b"This is not a jpeg image content", "image/jpeg")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Invalid or unsupported image file", response.json()["detail"])

    def test_09_empty_file_upload(self):
        """Test POST /predict/image returns HTTP 400 for empty upload."""
        response = self.client.post(
            "/predict/image",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("empty (0 bytes)", response.json()["detail"])

    def test_10_custom_uncertainty_threshold(self):
        """Test POST /predict/image respects custom uncertainty_threshold."""
        with open(self.real_image_path, "rb") as f:
            response = self.client.post(
                "/predict/image?uncertainty_threshold=0.99999",
                files={"file": ("real_face.jpg", f, "image/jpeg")},
            )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["uncertainty_threshold"], 0.99999)
        pred = data["predictions"][0]
        if pred["score"] is not None and pred["score"] < 0.99999:
            self.assertEqual(pred["label"], "INCONCLUSIVE")
            self.assertEqual(pred["reason"], "low_confidence")
        else:
            self.assertEqual(pred["label"], "INCONCLUSIVE")

    def test_11_invalid_query_parameters(self):
        """Test invalid query parameters produce 422 Unprocessable Entity."""
        with open(self.real_image_path, "rb") as f:
            # Threshold out of range (< 0.50)
            res = self.client.post(
                "/predict/image?uncertainty_threshold=0.2",
                files={"file": ("face.jpg", f, "image/jpeg")},
            )
            self.assertEqual(res.status_code, 422)

    def test_12_frontend_static_serving(self):
        """Test that the web frontend UI and built bundle assets are served properly."""
        resp_root = self.client.get("/")
        self.assertEqual(resp_root.status_code, 200)
        script = re.search(r'<script[^>]* src="([^"]+\.js)"', resp_root.text)
        stylesheet = re.search(r'<link[^>]* href="([^"]+\.css)"', resp_root.text)
        self.assertIsNotNone(script)
        self.assertIsNotNone(stylesheet)
        self.assertEqual(self.client.get(script.group(1)).status_code, 200)
        self.assertEqual(self.client.get(stylesheet.group(1)).status_code, 200)

    def test_13_gradcam_payload_generation(self):
        """Test that POST /predict/image generates Grad-CAM spatial attribution artifacts."""
        with open(self.real_image_path, "rb") as f:
            response = self.client.post(
                "/predict/image?include_gradcam=true",
                files={"file": ("real_face.jpg", f, "image/jpeg")},
            )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertGreaterEqual(data["faces_detected"], 1)

        pred = data["predictions"][0]
        self.assertTrue(pred["face_crop_base64"].startswith("data:image/jpeg;base64,"))
        self.assertTrue(pred["gradcam_heatmap_base64"].startswith("data:image/jpeg;base64,"))
        self.assertTrue(pred["gradcam_overlay_base64"].startswith("data:image/jpeg;base64,"))


if __name__ == "__main__":
    unittest.main()
