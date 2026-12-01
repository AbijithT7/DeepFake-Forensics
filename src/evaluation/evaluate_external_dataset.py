"""Evaluate the active image classifier on a labeled directory or test CSV.

Evaluates the production image verdict, stores each model's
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
import hashlib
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
SPECIALIST_KEYS = ["authenticity", "portrait_context", "community_vit", "efficientnet"]


def iter_dataset(dataset_dir: Path) -> Iterable[Dict[str, str]]:
    """Read test rows in a manifest or images in real/ and fake/ folders."""
    if dataset_dir.is_file():
        with dataset_dir.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not {"path", "label"}.issubset(reader.fieldnames or []):
                raise ValueError("A test manifest must include path and label columns.")
            for row in reader:
                if row.get("split", "test") != "test":
                    continue
                path = (dataset_dir.parent / row["path"]).resolve()
                label = row["label"]
                if label not in {"REAL", "FAKE"}:
                    raise ValueError(f"Unknown test label {label!r} for {path}")
                if row.get("sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError(f"Test image checksum mismatch for {path}")
                yield {"path": str(path), "manifest_path": row["path"],
                       "actual_label": label, "subset": row.get("subset", ""),
                       "category": "real" if label == "REAL" else row.get("source") or "fake"}
        return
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
    no_face = [r for r in records if r[prediction_key] == "NO_FACE"]
    conclusive = [r for r in records if r[prediction_key] in {"REAL", "FAKE"}]

    n_fakes = len(fakes)
    n_reals = len(reals)
    n_inconclusive = len(inconclusive)
    n_conclusive = len(conclusive)

    # 1. Abstention rate
    abstentions = {"INCONCLUSIVE", "NO_FACE"}
    abstention_rate = round(100 * (n_inconclusive + len(no_face)) / total, 2) if total else 0.0
    abstention_binary = [int(r[prediction_key] in abstentions) for r in records]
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
        "strict_accuracy_percent": round(100 * (tp + tn) / total, 2) if total else 0.0,
        "fakes_total": n_fakes,
        "reals_total": n_reals,
        "conclusive_count": n_conclusive,
        "inconclusive_count": n_inconclusive,
        "no_face_count": len(no_face),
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
            "labels": ["REAL", "FAKE", "INCONCLUSIVE", "NO_FACE"],
            "tp_fakes_detected": tp,
            "fn_fakes_as_real": sum(1 for r in fakes if r[prediction_key] == "REAL"),
            "fakes_abstentions": sum(1 for r in fakes if r[prediction_key] in abstentions),
            "tn_reals_authenticated": tn,
            "fp_reals_as_fake": fp,
            "reals_abstentions": sum(1 for r in reals if r[prediction_key] in abstentions),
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
            "faces_detected": getattr(result, "faces_detected", None),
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
                "path": item.get("manifest_path", item["path"]),
                "actual_label": item["actual_label"],
                "category": item["category"],
                # Labeled as production_ensemble (never EfficientNet)
                "production_verdict": eval_res["verdict"],
                "production_score": eval_res["score"],
                "production_reason": eval_res["reason"],
                "faces_detected": eval_res.get("faces_detected"),
                "verdict_engine": eval_res["verdict_engine"],
                "primary_trigger": eval_res["primary_trigger"],
                "triggering_models": ";".join(eval_res["triggering_models"]),
                # Individual model scores stored in separate columns
                "score_authenticity": scores.get("authenticity"),
                "label_authenticity": labels.get("authenticity"),
                "score_portrait_context": scores.get("portrait_context"),
                "label_portrait_context": labels.get("portrait_context"),
                "score_community_vit": scores.get("community_vit"),
                "label_community_vit": labels.get("community_vit"),
                "score_efficientnet": scores.get("efficientnet"),
                "label_efficientnet": labels.get("efficientnet"),
            }
            if "subset" in item:
                record["subset"] = item["subset"]
            records.append(record)

        if not records:
            raise ValueError(f"No test images found in {dataset_dir}")
        fields = list(records[0])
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
        subsets = defaultdict(list)
        for record in records:
            if record.get("subset"):
                subsets[record["subset"]].append(record)
        if subsets:
            summary["by_subset"] = {name: compute_production_metrics(rows) for name, rows in subsets.items()}
        if records[0]["verdict_engine"] in ("face_ensemble", "unified_forensics"):
            eligible = [r for r in records if r["faces_detected"] and r["production_reason"] != "no_usable_face"]
            summary["face_gate"] = {
                "no_face": sum(r["production_verdict"] == "NO_FACE" for r in records),
                "all_faces_rejected": sum(r["production_reason"] == "no_usable_face" for r in records),
                "images_with_usable_faces": compute_production_metrics(eligible),
            }

        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self._write_markdown(summary, output_dir / "report.md")
        return summary

    @staticmethod
    def _write_markdown(summary: Dict[str, Any], path: Path) -> None:
        lines = [
            "# External Dataset Evaluation (Production Image Verdict)",
            "",
            f"Images: {summary['images']}",
            "",
            "## Overall Metrics",
            "",
            "| Evaluation Target | Strict Accuracy | Fake Recall (All Fakes) | Abstention Rate | Authentic FPR | Conclusive Accuracy |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, values in summary["overall"].items():
            lines.append(
                f"| **{name}** | {values['strict_accuracy_percent']:.2f}% | {values['fake_recall_all_fakes_percent']:.2f}% (CI: {values['fake_recall_ci_95']}) "
                f"| {values['abstention_rate_percent']:.2f}% (CI: {values['abstention_ci_95']}) "
                f"| {values['fpr_on_authentic_percent']:.2f}% (CI: {values['fpr_ci_95']}) "
                f"| {values['conclusive_accuracy_percent']:.2f}% (CI: {values['conclusive_accuracy_ci_95']}) |"
            )

        if "face_gate" in summary:
            gate = summary["face_gate"]
            faces = gate["images_with_usable_faces"]
            lines.extend([
                "",
                "## Face detection and classification",
                "",
                f"The detector found no face in {gate['no_face']} uploads. All detected faces failed "
                f"quality checks in {gate['all_faces_rejected']} more.",
                "",
                f"Of the {faces['total_images']} uploads with a usable face, "
                f"{faces['strict_accuracy_percent']:.2f}% received the correct label, counting "
                f"the {faces['inconclusive_count']} inconclusive results as misses.",
            ])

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
    parser.add_argument("dataset_dir", type=Path, help="Directory containing real/ and fake/, or a labeled test CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/external_evaluation"))
    args = parser.parse_args()
    summary = ExternalDatasetEvaluator().run(args.dataset_dir, args.output_dir)
    print(f"Evaluated {summary['images']} image(s). Outputs: {args.output_dir}")


if __name__ == "__main__":
    main()

