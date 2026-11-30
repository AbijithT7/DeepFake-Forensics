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
            reason = "no_high_confidence_fake_signal"
            score = 0.20
            primary = None
            triggers = []
            scores = {"efficientnet": 0.05, "vit": 0.08, "community_vit": 0.10, "sbi": 0.01, "hybrid_srm": 0.02}
        elif "fake2" in name:
            verdict = "INCONCLUSIVE"
            reason = "low_confidence"
            score = 0.50
            primary = None
            triggers = []
            scores = {"efficientnet": 0.60, "vit": 0.50, "community_vit": 0.40, "sbi": 0.10, "hybrid_srm": 0.30}
        else:
            verdict = "FAKE"
            reason = "specialist_threshold_exceeded"
            score = 0.98
            primary = "community_vit"
            triggers = ["community_vit"]
            scores = {"efficientnet": 0.70, "vit": 0.85, "community_vit": 1.0, "sbi": 0.02, "hybrid_srm": 0.40}

        pred = SimpleNamespace(
            label=verdict,
            score=score,
            reason=reason,
            primary_trigger=primary,
            triggering_models=triggers,
            available_scores=scores,
            efficientnet={"label": "FAKE" if scores["efficientnet"] >= 0.5 else "REAL"},
            vit={"label": "FAKE" if scores["vit"] >= 0.5 else "REAL"},
            community_vit={"label": "FAKE" if scores["community_vit"] >= 0.5 else "REAL"},
            sbi={"label": "FAKE" if scores["sbi"] >= 0.5 else "REAL"},
            hybrid_srm={"label": "FAKE" if scores["hybrid_srm"] >= 0.5 else "REAL"},
        )
        return SimpleNamespace(
            verdict=verdict,
            final_prediction=pred,
            active_verdict_engine="v3",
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
            # Ensemble never labeled as EfficientNet
            self.assertNotIn("efficientnet", summary["overall"])
            self.assertIn("production_ensemble", summary["overall"])

            # 2 fakes: 1 detected (fake.jpg), 1 abstention (fake2.png) -> 50% fake recall over all fakes
            self.assertEqual(overall["fake_recall_all_fakes_percent"], 50.0)
            # 1 real: 0 false alarms (it abstained) -> 0% FPR on authentic
            self.assertEqual(overall["fpr_on_authentic_percent"], 0.0)
            # 2 abstentions out of 3 total -> 66.67% abstention rate
            self.assertEqual(overall["abstention_rate_percent"], 66.67)
            # 1 conclusive result (fake.jpg which is correct) -> 100% conclusive accuracy
            self.assertEqual(overall["conclusive_accuracy_percent"], 100.0)
            self.assertGreaterEqual(write_text.call_count, 2)

    def test_compute_production_metrics_rates_and_abstentions(self):
        records = [
            {"actual_label": "REAL", "production_verdict": "REAL"},
            {"actual_label": "REAL", "production_verdict": "FAKE"},        # 1 FP out of 2 reals -> FPR = 50%
            {"actual_label": "FAKE", "production_verdict": "FAKE"},        # 1 TP
            {"actual_label": "FAKE", "production_verdict": "INCONCLUSIVE"}, # 1 abstention -> recall over all fakes = 50%
        ]
        m = compute_production_metrics(records, "production_verdict")
        self.assertEqual(m["total_images"], 4)
        self.assertEqual(m["strict_accuracy_percent"], 50.0)
        self.assertEqual(m["abstention_rate_percent"], 25.0)
        self.assertEqual(m["fake_recall_all_fakes_percent"], 50.0)
        self.assertEqual(m["fpr_on_authentic_percent"], 50.0)
        # Conclusive are 3 images: 2 correct (REAL==REAL, FAKE==FAKE), 1 wrong (REAL==FAKE) -> 66.67%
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
        self.assertEqual(metrics["abstention_rate_percent"], 100.)
        self.assertEqual(metrics["confusion_matrix"]["reals_abstentions"], 1)

    def test_manifest_evaluates_only_test_rows_and_verifies_the_image(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            photo = root / "photo.jpg"
            photo.write_bytes(b"sample file")
            digest = hashlib.sha256(photo.read_bytes()).hexdigest()
            manifest = root / "images.csv"
            manifest.write_text("path,label,split,sha256\n"
                                "training.jpg,FAKE,train,\n"
                                f"photo.jpg,REAL,test,{digest}\n")
            self.assertEqual([r["path"] for r in iter_dataset(manifest)], [str(photo.resolve())])
            photo.write_bytes(b"different file")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                list(iter_dataset(manifest))


if __name__ == "__main__":
    unittest.main()

