"""Tests for external-dataset discovery, production metrics, and artifact generation."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from unittest.mock import mock_open, patch
from pathlib import Path
from types import SimpleNamespace

from src.evaluation.evaluate_external_dataset import (
    ExternalDatasetEvaluator,
    compute_production_metrics,
    iter_dataset,
)


class FakeProductionEngine:
    device = "cpu"

    def predict_image(self, path, **_kwargs):
        name = Path(path).name
        if "real" in name:
            verdict = "INCONCLUSIVE"
            reason = "uncertain_face_score"
            score = 0.50
            scores = {"authenticity": 0.45, "portrait_context": 0.42, "community_vit": 0.10, "efficientnet": 0.05}
        elif "fake2" in name:
            verdict = "INCONCLUSIVE"
            reason = "uncertain_face_score"
            score = 0.50
            scores = {"authenticity": 0.50, "portrait_context": 0.40, "community_vit": 0.40, "efficientnet": 0.50}
        else:
            verdict = "FAKE"
            reason = "unified_forensic_score"
            score = 0.98
            scores = {"authenticity": 0.98, "portrait_context": 0.92, "community_vit": 0.99, "efficientnet": 0.70}

        pred = SimpleNamespace(
            label=verdict,
            score=score,
            reason=reason,
            primary_trigger=None,
            triggering_models=[],
            available_scores=scores,
            authenticity={"label": "FAKE" if scores["authenticity"] >= 0.5 else "REAL"},
            portrait_context={"label": "FAKE" if scores["portrait_context"] >= 0.5 else "REAL"},
            community_vit={"label": "FAKE" if scores["community_vit"] >= 0.5 else "REAL"},
            efficientnet={"label": "FAKE" if scores["efficientnet"] >= 0.5 else "REAL"},
        )
        return SimpleNamespace(
            verdict=verdict,
            final_prediction=pred,
            faces_detected=1,
            active_verdict_engine="unified_forensics",
        )


class TestExternalEvaluation(unittest.TestCase):
    def test_mock_dataset_evaluates_production_ensemble_and_separate_columns(self):
        mock_items = [
            {"path": "mock/real/real.jpg", "actual_label": "REAL", "category": "real"},
            {"path": "mock/fake/diffusion/fake.jpg", "actual_label": "FAKE", "category": "diffusion"},
            {"path": "mock/fake/swap/fake2.png", "actual_label": "FAKE", "category": "swap"},
        ]
        with patch("src.evaluation.evaluate_external_dataset.iter_dataset", return_value=mock_items), \
             patch.object(Path, "mkdir"), patch.object(Path, "open", mock_open()), \
             patch.object(Path, "write_text") as write_text:
            evaluator = ExternalDatasetEvaluator(engine=FakeProductionEngine())
            summary = evaluator.run(Path("mock"), Path("output"))
            self.assertEqual(summary["images"], 3)
            self.assertEqual(set(summary["by_fake_category"]), {"diffusion", "swap"})
            overall = summary["overall"]["production_ensemble"]
            self.assertNotIn("efficientnet", summary["overall"])
            self.assertIn("production_ensemble", summary["overall"])
            self.assertEqual(overall["fake_recall_all_fakes_percent"], 50.0)
            self.assertEqual(overall["fpr_on_authentic_percent"], 0.0)
            self.assertEqual(overall["abstention_rate_percent"], 66.67)
            self.assertEqual(overall["conclusive_accuracy_percent"], 100.0)
            self.assertGreaterEqual(write_text.call_count, 2)

    def test_compute_production_metrics_rates_and_abstentions(self):
        records = [
            {"actual_label": "REAL", "production_verdict": "REAL"},
            {"actual_label": "REAL", "production_verdict": "FAKE"},
            {"actual_label": "FAKE", "production_verdict": "FAKE"},
            {"actual_label": "FAKE", "production_verdict": "INCONCLUSIVE"},
        ]
        m = compute_production_metrics(records, "production_verdict")
        self.assertEqual(m["total_images"], 4)
        self.assertEqual(m["strict_accuracy_percent"], 50.0)
        self.assertEqual(m["abstention_rate_percent"], 25.0)
        self.assertEqual(m["fake_recall_all_fakes_percent"], 50.0)
        self.assertEqual(m["fpr_on_authentic_percent"], 50.0)
        self.assertEqual(m["conclusive_accuracy_percent"], 66.67)

    def test_dataset_requires_real_and_fake_roots(self):
        with patch.object(Path, "is_dir", return_value=False):
            with self.assertRaises(ValueError):
                list(iter_dataset(Path("mock")))

    def test_no_face_is_counted_separately_among_abstentions(self):
        metrics = compute_production_metrics([
            {"actual_label": "REAL", "production_verdict": "NO_FACE"},
            {"actual_label": "FAKE", "production_verdict": "INCONCLUSIVE"},
        ])
        self.assertEqual(metrics["no_face_count"], 1)
        self.assertEqual(metrics["inconclusive_count"], 1)
        self.assertEqual(metrics["abstention_rate_percent"], 100.0)
        self.assertEqual(metrics["confusion_matrix"]["reals_abstentions"], 1)

    def test_manifest_evaluates_only_test_rows_and_verifies_the_image(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            photo = root / "photo.jpg"
            photo.write_bytes(b"sample file")
            digest = hashlib.sha256(photo.read_bytes()).hexdigest()
            manifest = root / "images.csv"
            manifest.write_text(
                "path,label,split,sha256\n"
                "training.jpg,FAKE,train,\n"
                f"photo.jpg,REAL,test,{digest}\n",
                encoding="utf-8",
            )
            self.assertEqual([r["path"] for r in iter_dataset(manifest)], [str(photo.resolve())])
            photo.write_bytes(b"different file")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                list(iter_dataset(manifest))


if __name__ == "__main__":
    unittest.main()
