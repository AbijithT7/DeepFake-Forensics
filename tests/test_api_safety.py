import asyncio
import io
import unittest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from PIL import Image

from src.api.app import app, get_engine, get_limiter, InferenceConcurrencyLimiter
from src.image_detection.inference import (
    DeepFakeInferenceEngine,
    FaceCropArtifact,
    FacePrediction,
    ImageInferenceResult,
    ImageTooLargeError,
)


class TestAPISafety(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.mock_engine = MagicMock(spec=DeepFakeInferenceEngine)
        self.mock_engine.active_engine = "v3"
        self.mock_engine.v3_thresholds = {
            "efficientnet": 0.90,
            "vit": 0.90,
            "community_vit": 1.00,
            "sbi": 0.9997,
            "hybrid_srm": 0.90,
        }
        self.mock_engine.is_ready = True
        self.mock_engine.primary_model = MagicMock()
        self.mock_engine.secondary_model = MagicMock()
        self.mock_engine.community_vit_model = MagicMock()
        self.mock_engine.sbi_model = MagicMock()
        self.mock_engine.hybrid_srm_model = MagicMock()
        self.mock_engine.image_type_router = None
        self.mock_engine.routing_policy = "safeguard"
        app.dependency_overrides[get_engine] = lambda: self.mock_engine

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_upload_exceeding_15mb_rejected_413(self):
        # 16 MB dummy payload
        huge_bytes = b"0" * (16 * 1024 * 1024)
        response = self.client.post(
            "/predict/image",
            files={"file": ("huge.jpg", huge_bytes, "image/jpeg")},
        )
        self.assertEqual(response.status_code, 413)
        self.assertIn("exceeds the maximum allowed limit", response.json()["detail"])

    def test_decoded_pixels_exceeding_40mp_rejected_422(self):
        self.mock_engine.predict_image.side_effect = ImageTooLargeError(
            "Decoded image dimensions exceed maximum allowed limit of 40000000 pixels"
        )
        small_valid = io.BytesIO()
        Image.new("RGB", (20, 20), color="white").save(small_valid, format="JPEG")
        small_valid.seek(0)

        response = self.client.post(
            "/predict/image",
            files={"file": ("large.jpg", small_valid.getvalue(), "image/jpeg")},
        )
        self.assertEqual(response.status_code, 422)
        self.assertIn("exceed", response.json()["detail"])

    def test_queue_overflow_returns_503_with_retry_after(self):
        limiter = get_limiter()
        # Artificially saturate limiter
        limiter.in_flight = limiter.max_concurrency + limiter.max_queue

        img_buf = io.BytesIO()
        Image.new("RGB", (30, 30), color="red").save(img_buf, format="JPEG")
        img_buf.seek(0)

        try:
            response = self.client.post(
                "/predict/image",
                files={"file": ("test.jpg", img_buf.getvalue(), "image/jpeg")},
            )
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.headers.get("retry-after"), "5")
            self.assertIn("queue", response.json()["detail"])
        finally:
            limiter.in_flight = 0

    def test_concurrent_requests_independent_results(self):
        def fake_predict(image_input, **kwargs):
            # Return different result based on image content / length
            val = len(image_input)
            return ImageInferenceResult(
                status="success",
                faces_detected=1,
                model_name="mock",
                checkpoint_path="mock",
                execution_device="cpu",
                uncertainty_threshold=0.6,
                message=f"payload_len_{val}",
                predictions=[],
                active_verdict_engine="v3",
                verdict_source="specialist_any_fake_v3",
            )

        self.mock_engine.predict_image.side_effect = fake_predict

        buf1 = io.BytesIO()
        Image.new("RGB", (20, 20), color="green").save(buf1, format="JPEG")
        buf2 = io.BytesIO()
        Image.new("RGB", (50, 50), color="yellow").save(buf2, format="JPEG")

        resp1 = self.client.post(
            "/predict/image",
            files={"file": ("img1.jpg", buf1.getvalue(), "image/jpeg")},
        )
        resp2 = self.client.post(
            "/predict/image",
            files={"file": ("img2.jpg", buf2.getvalue(), "image/jpeg")},
        )

        self.assertEqual(resp1.status_code, 200)
        self.assertEqual(resp2.status_code, 200)
        self.assertNotEqual(resp1.json()["message"], resp2.json()["message"])


if __name__ == "__main__":
    unittest.main()
