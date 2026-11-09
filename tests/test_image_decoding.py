"""
Unit Tests for Pillow-first single-decode image pipeline and EXIF handling (Item 3).

Guarantees:
- Decode once with Pillow, apply exif_transpose, and derive OpenCV array from that same image.
- JPEG orientation 6 (stored 40x80 -> displayed 80x40) yields matching dimensions in both cv_img and pil_img.
- CMYK, palette (P), alpha (RGBA), 16-bit (I), and animated (GIF) images are handled cleanly.
- Corrupt and truncated images raise InvalidImageError and return clean 4xx HTTP responses, never 500.
"""

from __future__ import annotations

import io
import unittest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from src.api.app import app, get_engine
from src.image_detection.inference import DeepFakeInferenceEngine, InvalidImageError


class TestImageDecodingPipeline(unittest.TestCase):
    def setUp(self):
        self.engine = DeepFakeInferenceEngine(auto_load=False, load_router=False)

    def test_orientation_6_exif_transposed_matching_dimensions(self):
        """JPEG with EXIF orientation 6 (stored 40x80 -> displayed 80x40) matches in every representation."""
        # Create an image stored as width 40, height 80
        img = Image.new("RGB", (40, 80), color=(100, 150, 200))
        # EXIF tag 0x0112 is Orientation. Orientation 6 = rotate 270 CW (90 CCW to display 80x40)
        exif = img.getexif()
        exif[0x0112] = 6

        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif)
        jpeg_bytes = buf.getvalue()

        cv_img, pil_img = self.engine.validate_and_read_image(jpeg_bytes)

        # Transposed displayed dimensions: width 80, height 40
        self.assertEqual(pil_img.size, (80, 40))
        # cv_img shape is (height, width, channels)
        self.assertEqual(cv_img.shape[:2], (40, 80))

    def test_cmyk_image_handled_gracefully(self):
        """CMYK images are cleanly converted to RGB without failure."""
        img = Image.new("CMYK", (60, 60), color=(0, 100, 100, 0))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")

        cv_img, pil_img = self.engine.validate_and_read_image(buf.getvalue())
        self.assertEqual(pil_img.mode, "RGB")
        self.assertEqual(cv_img.shape, (60, 60, 3))

    def test_palette_image_handled_gracefully(self):
        """Palette (P mode) images are cleanly converted to RGB."""
        img = Image.new("P", (50, 50))
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        cv_img, pil_img = self.engine.validate_and_read_image(buf.getvalue())
        self.assertEqual(pil_img.mode, "RGB")
        self.assertEqual(cv_img.shape, (50, 50, 3))

    def test_alpha_image_rgba_handled_gracefully(self):
        """RGBA images are cleanly converted to RGB and BGR."""
        img = Image.new("RGBA", (50, 50), color=(255, 0, 0, 128))
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        cv_img, pil_img = self.engine.validate_and_read_image(buf.getvalue())
        self.assertEqual(pil_img.mode, "RGB")
        self.assertEqual(cv_img.shape, (50, 50, 3))

    def test_16bit_image_handled_gracefully(self):
        """16-bit integer (I mode) images are handled cleanly."""
        img = Image.new("I;16", (50, 50), color=32000)
        buf = io.BytesIO()
        img.save(buf, format="TIFF")

        cv_img, pil_img = self.engine.validate_and_read_image(buf.getvalue())
        self.assertEqual(pil_img.mode, "RGB")
        self.assertEqual(cv_img.shape, (50, 50, 3))

    def test_animated_gif_handled_gracefully(self):
        """Animated GIF with multiple frames cleanly uses the first frame."""
        f1 = Image.new("RGB", (50, 50), color="blue")
        f2 = Image.new("RGB", (50, 50), color="red")
        buf = io.BytesIO()
        f1.save(buf, format="GIF", save_all=True, append_images=[f2])

        cv_img, pil_img = self.engine.validate_and_read_image(buf.getvalue())
        self.assertEqual(pil_img.mode, "RGB")
        self.assertEqual(cv_img.shape, (50, 50, 3))

    def test_corrupt_bytes_raise_invalid_image_error(self):
        """Garbage / corrupt bytes raise InvalidImageError."""
        with self.assertRaises(InvalidImageError):
            self.engine.validate_and_read_image(b"not_an_image_random_garbage_bytes")

    def test_truncated_image_raises_invalid_image_error(self):
        """Truncated image stream raises InvalidImageError."""
        img = Image.new("RGB", (100, 100), color="green")
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        truncated_bytes = buf.getvalue()[:len(buf.getvalue()) // 4]

        with self.assertRaises(InvalidImageError):
            self.engine.validate_and_read_image(truncated_bytes)

    def test_api_returns_400_for_corrupt_image(self):
        """FastAPI /predict/image returns clean 400 Bad Request, never 500, for corrupt images."""
        mock_engine = MagicMock()
        mock_engine.is_ready = True
        mock_engine.predict_image.side_effect = InvalidImageError("Could not decode image")
        app.dependency_overrides[get_engine] = lambda: mock_engine
        try:
            client = TestClient(app)
            response = client.post(
                "/predict/image",
                files={"file": ("corrupt.jpg", b"corrupted_non_image_payload", "image/jpeg")},
            )
        finally:
            app.dependency_overrides.clear()

        self.assertEqual(response.status_code, 400)
        self.assertIn("detail", response.json())


if __name__ == "__main__":
    unittest.main()
