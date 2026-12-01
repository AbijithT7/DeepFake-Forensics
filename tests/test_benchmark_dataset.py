"""
Unit tests for Dataset Inspection, Validation, and Benchmark Split Integrity.
"""

import csv
import json
from pathlib import Path
import unittest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
REAL_FAKE_DIR = DATASETS_DIR / "real_and_fake_face"
BENCHMARK_DIR = DATASETS_DIR / "benchmark"
METADATA_CSV = DATASETS_DIR / "metadata.csv"
BENCHMARK_CSV = BENCHMARK_DIR / "benchmark_splits.csv"


class TestBenchmarkDatasetIntegrity(unittest.TestCase):
    """Test suite ensuring dataset validity and split fidelity."""

    def test_metadata_csv_structure_and_row_count(self):
        """Verify datasets/metadata.csv exists with correct schema and 2041 rows."""
        self.assertTrue(METADATA_CSV.is_file(), f"Missing metadata file: {METADATA_CSV}")

        with open(METADATA_CSV, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            required_cols = {"filename", "class_label", "dimensions", "image_format"}
            self.assertTrue(required_cols.issubset(set(reader.fieldnames or [])),
                            f"Missing required columns in metadata.csv: {required_cols - set(reader.fieldnames or [])}")
            rows = list(reader)

        self.assertEqual(len(rows), 2041, f"Expected 2041 rows in metadata.csv, found {len(rows)}")

        real_count = sum(1 for r in rows if r["class_label"] == "REAL")
        fake_count = sum(1 for r in rows if r["class_label"] == "FAKE")
        self.assertEqual(real_count, 1081, f"Expected 1081 REAL images, got {real_count}")
        self.assertEqual(fake_count, 960, f"Expected 960 FAKE images, got {fake_count}")

        # Check dimensions and format consistency
        for r in rows:
            self.assertEqual(r["dimensions"], "600x600", f"Unexpected dimension in {r['filename']}")
            self.assertEqual(r["image_format"], "JPEG", f"Unexpected format in {r['filename']}")

    def test_original_dataset_is_untouched(self):
        """Verify original training_real and training_fake counts are unmodified."""
        real_images = list((REAL_FAKE_DIR / "training_real").glob("*.jpg"))
        fake_images = list((REAL_FAKE_DIR / "training_fake").glob("*.jpg"))
        self.assertEqual(len(real_images), 1081, "Original training_real count has changed!")
        self.assertEqual(len(fake_images), 960, "Original training_fake count has changed!")

    def test_benchmark_split_directories_and_counts(self):
        """Verify benchmark directory structure and exact counts per split."""
        self.assertTrue(BENCHMARK_DIR.is_dir(), "Benchmark directory not found!")

        expected_counts = {
            ("train", "real"): 757,
            ("train", "fake"): 672,
            ("valid", "real"): 162,
            ("valid", "fake"): 144,
            ("test", "real"): 162,
            ("test", "fake"): 144,
        }

        actual_counts = {}
        for (split, cls_name), expected in expected_counts.items():
            folder = BENCHMARK_DIR / split / cls_name
            self.assertTrue(folder.is_dir(), f"Missing split directory: {folder}")
            files = list(folder.glob("*.jpg"))
            actual_counts[(split, cls_name)] = len(files)
            self.assertEqual(len(files), expected,
                             f"Mismatch in {split}/{cls_name}: expected {expected}, got {len(files)}")

        train_total = actual_counts[("train", "real")] + actual_counts[("train", "fake")]
        valid_total = actual_counts[("valid", "real")] + actual_counts[("valid", "fake")]
        test_total = actual_counts[("test", "real")] + actual_counts[("test", "fake")]

        self.assertEqual(train_total, 1429)
        self.assertEqual(valid_total, 306)
        self.assertEqual(test_total, 306)
        self.assertEqual(train_total + valid_total + test_total, 2041)

    def test_splits_are_mutually_exclusive(self):
        """Verify that no image is shared between train, validation, or test sets."""
        train_names = {p.name for p in (BENCHMARK_DIR / "train").rglob("*.jpg")}
        valid_names = {p.name for p in (BENCHMARK_DIR / "valid").rglob("*.jpg")}
        test_names = {p.name for p in (BENCHMARK_DIR / "test").rglob("*.jpg")}

        train_val_overlap = train_names.intersection(valid_names)
        train_test_overlap = train_names.intersection(test_names)
        val_test_overlap = valid_names.intersection(test_names)

        self.assertEqual(len(train_val_overlap), 0, f"Leakage: Train/Val overlap: {train_val_overlap}")
        self.assertEqual(len(train_test_overlap), 0, f"Leakage: Train/Test overlap: {train_test_overlap}")
        self.assertEqual(len(val_test_overlap), 0, f"Leakage: Val/Test overlap: {val_test_overlap}")

    def test_benchmark_split_metadata_csv(self):
        """Verify benchmark_splits.csv exists and has 2041 rows."""
        self.assertTrue(BENCHMARK_CSV.is_file(), f"Missing {BENCHMARK_CSV}")
        with open(BENCHMARK_CSV, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        self.assertEqual(len(rows), 2041)
        splits = {r["split"] for r in rows}
        self.assertEqual(splits, {"train", "valid", "test"})

    def test_benchmark_images_can_be_opened(self):
        """Sample benchmark images across splits and verify PIL opening and dimensions."""
        for split in ["train", "valid", "test"]:
            for cls_name in ["real", "fake"]:
                folder = BENCHMARK_DIR / split / cls_name
                images = list(folder.glob("*.jpg"))
                self.assertGreater(len(images), 0)
                # Sample 5 images from each
                for img_path in images[:5]:
                    with Image.open(img_path) as img:
                        self.assertEqual(img.size, (600, 600))
                        self.assertEqual(img.format, "JPEG")


if __name__ == "__main__":
    unittest.main()
