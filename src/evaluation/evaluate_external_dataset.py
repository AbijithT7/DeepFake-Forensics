"""Evaluate the production face pipeline on an external ``real/`` / ``fake/`` dataset.

Evaluates the real production verdict (Verdict Engine v3), stores each model's
scores in separate columns, and never labels the ensemble as EfficientNet.

Reports:
- Fake recall over ALL fake images (abstentions count as misses)
- Abstention rate
- False Positive Rate (FPR) on authentic images
- Accuracy on conclusive results
- Bootstrap 95% confidence intervals (1,000 resamples)

Run: ``python -m src.evaluation.evaluate_external_dataset DATASET_DIR``
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from src.image_detection.inference import (
    DEFAULT_UNCERTAINTY_THRESHOLD,
    DeepFakeInferenceEngine,
    ImageInferenceResult,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPECIALIST_KEYS = ["efficientnet", "vit", "community_vit", "sbi", "hybrid_srm"]


def iter_dataset(dataset_dir: Path) -> Iterable[Dict[str, str]]:
    """Yield images from ``real/`` and ``fake[/generation-type]/`` folders."""
    for label, root_name in (("REAL", "real"), ("FAKE", "fake")):
        root = dataset_dir / root_name
        if not root.is_dir():
            raise ValueError(f"Dataset must contain a '{root_name}/' folder: {root}")
        for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
            relative_parent = path.relative_to(root).parent
            category = "real" if label == "REAL" else (relative_parent.parts[0] if relative_parent.parts else "fake")
            yield {"path": str(path), "actual_label": label, "category": category}


def bootstrap_ci(binary_array: List[int], n_bootstrap: int = 1000, ci: float = 0.95) -> Tuple[float, float]:
    """Compute bootstrap percentile confidence interval for a proportion."""
    if not binary_array:
        return (0.0, 0.0)
    rng = np.random.RandomState(42)
    arr = np.array(binary_array, dtype=float)
    n = len(arr)
    boot_means = [rng.choice(arr, size=n, replace=True).mean() for _ in range(n_bootstrap)]
    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(boot_means, 100 * alpha))
    upper = float(np.percentile(boot_means, 100 * (1.0 - alpha)))
    return (round(lower * 100, 2), round(upper * 100, 2))


def compute_production_metrics(records: List[Dict[str, Any]], prediction_key: str = "production_verdict") -> Dict[str, Any]:
    """
    Computes rigorous evaluation metrics:
    - Fake recall over ALL fake images (abstentions count as misses)
    - Abstention rate
    - FPR on authentic images
    - Accuracy on conclusive results
    - Bootstrap 95% CIs
    """
    total = len(records)
    fakes = [r for r in records if r["actual_label"] == "FAKE"]
    reals = [r for r in records if r["actual_label"] == "REAL"]
    inconclusive = [r for r in records if r[prediction_key] == "INCONCLUSIVE"]
    conclusive = [r for r in records if r[prediction_key] in {"REAL", "FAKE"}]

    n_fakes = len(fakes)
    n_reals = len(reals)
    n_inconclusive = len(inconclusive)
    n_conclusive = len(conclusive)

    # 1. Abstention rate
    abstention_rate = round(100 * n_inconclusive / total, 2) if total else 0.0
    abstention_binary = [1 if r[prediction_key] == "INCONCLUSIVE" else 0 for r in records]
    abstention_ci = bootstrap_ci(abstention_binary)

    # 2. Fake recall over ALL fake images (abstentions count as misses)
    fake_hits = [1 if r[prediction_key] == "FAKE" else 0 for r in fakes]
    tp = sum(fake_hits)
    fake_recall = round(100 * tp / n_fakes, 2) if n_fakes else 0.0
    fake_recall_ci = bootstrap_ci(fake_hits) if n_fakes else (0.0, 0.0)

    # 3. FPR on authentic images
    fp_hits = [1 if r[prediction_key] == "FAKE" else 0 for r in reals]
    fp = sum(fp_hits)
    fpr = round(100 * fp / n_reals, 2) if n_reals else 0.0
    fpr_ci = bootstrap_ci(fp_hits) if n_reals else (0.0, 0.0)

    # 4. Accuracy among conclusive results
    conclusive_correct = [1 if r["actual_label"] == r[prediction_key] else 0 for r in conclusive]
    conclusive_acc = round(100 * sum(conclusive_correct) / n_conclusive, 2) if n_conclusive else 0.0
    conclusive_acc_ci = bootstrap_ci(conclusive_correct) if n_conclusive else (0.0, 0.0)

    # 5. Authentic Accuracy (TNR over all reals)
    tn = sum(1 for r in reals if r[prediction_key] == "REAL")
    real_recall = round(100 * tn / n_reals, 2) if n_reals else 0.0

    return {
        "total_images": total,
        "fakes_total": n_fakes,
        "reals_total": n_reals,
        "conclusive_count": n_conclusive,
        "inconclusive_count": n_inconclusive,
        "abstention_rate_percent": abstention_rate,
        "abstention_ci_95": list(abstention_ci),
        "fake_recall_all_fakes_percent": fake_recall,
        "fake_recall_ci_95": list(fake_recall_ci),
        "fpr_on_authentic_percent": fpr,
        "fpr_ci_95": list(fpr_ci),
        "conclusive_accuracy_percent": conclusive_acc,
        "conclusive_accuracy_ci_95": list(conclusive_acc_ci),
        "real_recall_percent": real_recall,
        "confusion_matrix": {
            "labels": ["REAL", "FAKE", "INCONCLUSIVE"],
            "tp_fakes_detected": tp,
            "fn_fakes_as_real": sum(1 for r in fakes if r[prediction_key] == "REAL"),
            "fakes_abstentions": sum(1 for r in fakes if r[prediction_key] == "INCONCLUSIVE"),
            "tn_reals_authenticated": tn,
            "fp_reals_as_fake": fp,
            "reals_abstentions": sum(1 for r in reals if r[prediction_key] == "INCONCLUSIVE"),
        },
    }


class ExternalDatasetEvaluator:
    """Evaluates external datasets using the production engine API entry point."""

    def __init__(
        self,
        engine: Optional[DeepFakeInferenceEngine] = None,
        threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
    ):
        self.engine = engine or DeepFakeInferenceEngine(auto_load=True)
        self.threshold = threshold

    def evaluate_image(self, path: Path) -> Dict[str, Any]:
        """Calls the production predict_image entry point directly."""
        result: ImageInferenceResult = self.engine.predict_image(
            path,
            uncertainty_threshold=self.threshold,
            include_gradcam=False,
        )
        final = result.final_prediction

        model_scores: Dict[str, Optional[float]] = {}
        model_labels: Dict[str, str] = {}

        avail = getattr(final, "available_scores", None) or {}
        for m in SPECIALIST_KEYS:
            model_scores[m] = avail.get(m)
            sub_pred = getattr(final, m, None)
            if sub_pred and isinstance(sub_pred, dict):
                model_labels[m] = sub_pred.get("label", "UNAVAILABLE")
            else:
                model_labels[m] = "AVAILABLE" if m in avail else "UNAVAILABLE"

        return {
            "verdict": final.label,
            "score": final.score,
            "reason": final.reason,
            "verdict_engine": getattr(result, "active_verdict_engine", "v3"),
            "primary_trigger": getattr(final, "primary_trigger", None),
            "triggering_models": getattr(final, "triggering_models", None) or [],
            "scores": model_scores,
            "labels": model_labels,
        }

    def run(self, dataset_dir: Path, output_dir: Path) -> Dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        records = []

        for item in iter_dataset(dataset_dir):
            eval_res = self.evaluate_image(Path(item["path"]))
            scores = eval_res["scores"]
            labels = eval_res["labels"]

            record = {
                "path": item["path"],
                "actual_label": item["actual_label"],
                "category": item["category"],
                # Labeled as production_ensemble (never EfficientNet)
                "production_verdict": eval_res["verdict"],
                "production_score": eval_res["score"],
                "production_reason": eval_res["reason"],
                "primary_trigger": eval_res["primary_trigger"],
                "triggering_models": ";".join(eval_res["triggering_models"]),
                # Individual model scores stored in separate columns
                "score_efficientnet": scores.get("efficientnet"),
                "score_vit": scores.get("vit"),
                "score_community_vit": scores.get("community_vit"),
                "score_sbi": scores.get("sbi"),
                "score_hybrid_srm": scores.get("hybrid_srm"),
                "label_efficientnet": labels.get("efficientnet"),
                "label_vit": labels.get("vit"),
                "label_community_vit": labels.get("community_vit"),
                "label_sbi": labels.get("sbi"),
                "label_hybrid_srm": labels.get("hybrid_srm"),
            }
            records.append(record)

        fields = list(records[0]) if records else ["path", "actual_label", "category"]
        csv_path = output_dir / "predictions.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)

        grouped = defaultdict(list)
        for record in records:
            grouped[record["category"]].append(record)

        summary = {
            "dataset": str(dataset_dir),
            "threshold": self.threshold,
            "images": len(records),
            "overall": {
                "production_ensemble": compute_production_metrics(records, "production_verdict"),
            },
            "by_fake_category": {
                name: {
                    "production_ensemble": compute_production_metrics(rows, "production_verdict"),
                }
                for name, rows in grouped.items()
                if name != "real"
            },
        }

        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self._write_markdown(summary, output_dir / "report.md")
        return summary

    @staticmethod
    def _write_markdown(summary: Dict[str, Any], path: Path) -> None:
        lines = [
            "# External Dataset Evaluation (Production Ensemble v3)",
            "",
            f"Images: {summary['images']}",
            "",
            "## Overall Metrics",
            "",
            "| Evaluation Target | Fake Recall (All Fakes) | Abstention Rate | Authentic FPR | Conclusive Accuracy |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, values in summary["overall"].items():
            lines.append(
                f"| **{name}** | {values['fake_recall_all_fakes_percent']:.2f}% (CI: {values['fake_recall_ci_95']}) "
                f"| {values['abstention_rate_percent']:.2f}% (CI: {values['abstention_ci_95']}) "
                f"| {values['fpr_on_authentic_percent']:.2f}% (CI: {values['fpr_ci_95']}) "
                f"| {values['conclusive_accuracy_percent']:.2f}% (CI: {values['conclusive_accuracy_ci_95']}) |"
            )

        for category, model_results in summary["by_fake_category"].items():
            lines.extend([
                "",
                f"### Fake Category: {category}",
                "",
                "| Evaluation Target | Fake Recall | Abstention Rate |",
                "|---|---:|---:|",
            ])
            for name, values in model_results.items():
                lines.append(
                    f"| **{name}** | {values['fake_recall_all_fakes_percent']:.2f}% | {values['abstention_rate_percent']:.2f}% |"
                )

        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/external_evaluation"))
    args = parser.parse_args()
    summary = ExternalDatasetEvaluator().run(args.dataset_dir, args.output_dir)
    print(f"Evaluated {summary['images']} image(s). Outputs: {args.output_dir}")


if __name__ == "__main__":
    main()

