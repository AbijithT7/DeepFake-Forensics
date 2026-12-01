"""
Baseline Evaluation Module for EfficientNet-B0 on Benchmark Test Split.

Evaluates the existing checkpoint (models/efficientnet_b0_best.pth) on the
prepared benchmark test split (datasets/benchmark/test/).

Features:
- Verifies checkpoint immutability via cryptographic SHA-256 hash
- Strict evaluation mode (torch.no_grad, eval()) without retraining or tuning
- Calculates Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix
- Computes detailed breakdowns across manipulation difficulty tiers (easy, mid, hard)
- Exports structured JSON report, confusion matrix visualization, and image-level predictions CSV
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.image_detection.efficientnet_model import (
    CLASS_NAMES,
    DeepfakeEfficientNetB0,
    get_eval_transform,
)
from src.image_detection.predict_efficientnet import load_efficientnet_model

DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "efficientnet_b0_best.pth"
DEFAULT_TEST_DIR = PROJECT_ROOT / "datasets" / "benchmark" / "test"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "baseline_benchmark_evaluation"


def compute_file_sha256(file_path: Path) -> str:
    """Compute and return the SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_fake_tier(filename: str) -> str:
    """Extract tier ('easy', 'mid', 'hard') from fake filename."""
    name_lower = filename.lower()
    if name_lower.startswith("easy_"):
        return "easy"
    if name_lower.startswith("mid_"):
        return "mid"
    if name_lower.startswith("hard_"):
        return "hard"
    return "real"


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: List[str],
    output_path: Path,
    title: str = "EfficientNet-B0 Baseline Confusion Matrix",
) -> None:
    """Save an annotated confusion matrix plot."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        title=title,
        ylabel="Ground Truth Label",
        xlabel="Predicted Label",
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14,
                fontweight="bold",
            )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def run_baseline_evaluation(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    test_dir: Path = DEFAULT_TEST_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> Dict[str, Any]:
    """Execute baseline evaluation on benchmark test partition."""
    print("\n" + "=" * 70)
    print(" BASELINE EVALUATION: EFFICIENTNET-B0 ON BENCHMARK TEST SET")
    print(f" Checkpoint: {checkpoint_path}")
    print(f" Test Directory: {test_dir}")
    print(f" Output Directory: {output_dir}")
    print("=" * 70)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    # 1. Cryptographic hash check before evaluation
    sha256_before = compute_file_sha256(checkpoint_path)
    print(f"\n[INFO] Checkpoint SHA-256 (pre-eval): {sha256_before}")

    # 2. Load model and set strictly to eval mode
    model, exec_device = load_efficientnet_model(checkpoint_path=checkpoint_path, device=device)
    model.eval()

    # 3. Load dataset with deterministic evaluation transform
    transform = get_eval_transform()
    test_dataset = ImageFolder(root=str(test_dir), transform=transform)

    print(f"[INFO] Dataset loaded from: {test_dir}")
    print(f"[INFO] Total Test Samples: {len(test_dataset)}")
    print(f"[INFO] Discovered Class Mapping: {test_dataset.class_to_idx}")
    print(f"[INFO] Canonical Model Classes:  {CLASS_NAMES}")

    # Ensure class indexing aligns: 'fake' -> 0, 'real' -> 1
    assert test_dataset.class_to_idx == {"fake": 0, "real": 1}, (
        f"Unexpected class mapping: {test_dataset.class_to_idx}"
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,  # Single-process for deterministic reproducibility
    )

    # 4. Inference loop
    all_targets: List[int] = []
    all_preds: List[int] = []
    all_probs_fake: List[float] = []
    all_probs_real: List[float] = []

    start_time = time.time()
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(exec_device)
            logits = model(images)
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_targets.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs_fake.extend(probs[:, 0].cpu().numpy().tolist())
            all_probs_real.extend(probs[:, 1].cpu().numpy().tolist())

    eval_duration = time.time() - start_time
    print(f"[INFO] Inference finished in {eval_duration:.2f} seconds.")

    # 5. Compute metrics
    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    y_prob_real = np.array(all_probs_real)

    total_samples = len(y_true)
    acc = float(accuracy_score(y_true, y_pred)) * 100.0

    # Overall precision, recall, f1 (weighted and macro)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)

    # Per-class metrics
    prec_classes, rec_classes, f1_classes, support_classes = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )

    # ROC-AUC (using probability of class 1: REAL)
    try:
        auc = float(roc_auc_score(y_true, y_prob_real)) * 100.0
    except Exception:
        auc = 0.0

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    # [[TN, FP], [FN, TP]]
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    fn, tp = int(cm[1, 0]), int(cm[1, 1])

    # 6. Detailed Tier / Category Breakdown
    tier_stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"total": 0, "correct": 0})
    prediction_records: List[Dict[str, Any]] = []

    for idx, (img_path_str, true_label) in enumerate(test_dataset.samples):
        path_obj = Path(img_path_str)
        pred_label = all_preds[idx]
        p_fake = all_probs_fake[idx]
        p_real = all_probs_real[idx]
        is_correct = (true_label == pred_label)
        tier = get_fake_tier(path_obj.name) if true_label == 0 else "real"

        tier_stats[tier]["total"] += 1
        if is_correct:
            tier_stats[tier]["correct"] += 1

        prediction_records.append({
            "filename": path_obj.name,
            "category_tier": tier,
            "ground_truth_index": true_label,
            "ground_truth_label": CLASS_NAMES[true_label],
            "predicted_index": pred_label,
            "predicted_label": CLASS_NAMES[pred_label],
            "fake_probability": round(p_fake * 100.0, 2),
            "real_probability": round(p_real * 100.0, 2),
            "is_correct": is_correct,
            "relative_path": str(path_obj.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        })

    tier_summary = {}
    for tier, stats in sorted(tier_stats.items()):
        total = stats["total"]
        correct = stats["correct"]
        acc_tier = (correct / total * 100.0) if total > 0 else 0.0
        tier_summary[tier] = {
            "total_samples": total,
            "correct_samples": correct,
            "accuracy_percent": round(acc_tier, 2),
        }

    # 7. Checkpoint immutability check
    sha256_after = compute_file_sha256(checkpoint_path)
    print(f"[INFO] Checkpoint SHA-256 (post-eval): {sha256_after}")
    assert sha256_before == sha256_after, "CRITICAL ERROR: Checkpoint file was modified during evaluation!"
    print("[INFO] Checkpoint integrity confirmed: File was not modified (SHA-256 verified).")

    # 8. Export structured report and visualizations
    output_dir.mkdir(parents=True, exist_ok=True)

    cm_plot_path = output_dir / "confusion_matrix.png"
    plot_confusion_matrix(cm, CLASS_NAMES, cm_plot_path)
    print(f"[INFO] Saved confusion matrix heatmap to: {cm_plot_path}")

    predictions_csv_path = output_dir / "predictions.csv"
    with open(predictions_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(prediction_records[0].keys()))
        writer.writeheader()
        writer.writerows(prediction_records)
    print(f"[INFO] Saved per-sample predictions to: {predictions_csv_path}")

    report_payload = {
        "evaluation_name": "EfficientNet-B0 Baseline Benchmark Evaluation",
        "evaluated_checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_after,
        "checkpoint_modified": False,
        "test_dataset_path": str(test_dir),
        "device": str(exec_device),
        "class_mapping": test_dataset.class_to_idx,
        "canonical_classes": CLASS_NAMES,
        "total_images_evaluated": total_samples,
        "real_images_count": int((y_true == 1).sum()),
        "fake_images_count": int((y_true == 0).sum()),
        "metrics": {
            "accuracy_percent": round(acc, 2),
            "roc_auc_percent": round(auc, 2),
            "weighted": {
                "precision_percent": round(prec_w * 100.0, 2),
                "recall_percent": round(rec_w * 100.0, 2),
                "f1_percent": round(f1_w * 100.0, 2),
            },
            "macro": {
                "precision_percent": round(prec_m * 100.0, 2),
                "recall_percent": round(rec_m * 100.0, 2),
                "f1_percent": round(f1_m * 100.0, 2),
            },
            "per_class": {
                "FAKE": {
                    "precision_percent": round(float(prec_classes[0]) * 100.0, 2),
                    "recall_percent": round(float(rec_classes[0]) * 100.0, 2),
                    "f1_percent": round(float(f1_classes[0]) * 100.0, 2),
                    "support": int(support_classes[0]),
                },
                "REAL": {
                    "precision_percent": round(float(prec_classes[1]) * 100.0, 2),
                    "recall_percent": round(float(rec_classes[1]) * 100.0, 2),
                    "f1_percent": round(float(f1_classes[1]) * 100.0, 2),
                    "support": int(support_classes[1]),
                },
            },
        },
        "confusion_matrix": {
            "labels": CLASS_NAMES,
            "raw_matrix": cm.tolist(),
            "true_negatives_fake_correct": tn,
            "false_positives_fake_as_real": fp,
            "false_negatives_real_as_fake": fn,
            "true_positives_real_correct": tp,
        },
        "tier_breakdown": tier_summary,
        "limitations_and_leakage_warning": (
            "A random image-level split is strictly a preliminary benchmark. The 960 fake "
            "images contain duplicate base identities that recur across easy, mid, and hard "
            "difficulty tiers, and real images lack subject identity metadata. High test accuracy "
            "on this partition does NOT demonstrate generalization to unseen identities."
        ),
    }

    report_json_path = output_dir / "baseline_evaluation_report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)
    print(f"[INFO] Saved comprehensive evaluation report to: {report_json_path}")

    # 9. Formatted Console Output
    print("\n" + "=" * 70)
    print(" BASELINE EVALUATION RESULTS SUMMARY")
    print("=" * 70)
    print(f" Images Evaluated:        {total_samples} (REAL: {report_payload['real_images_count']}, FAKE: {report_payload['fake_images_count']})")
    print(f" Class Mapping:           {test_dataset.class_to_idx} (0=FAKE, 1=REAL)")
    print(f" Checkpoint SHA-256:      {sha256_after[:16]}... (Unmodified)")
    print("-" * 70)
    print(f" Overall Accuracy:        {acc:.2f}%")
    print(f" Overall ROC-AUC:         {auc:.2f}%")
    print(f" Weighted F1-Score:       {f1_w * 100.0:.2f}%")
    print(f" Macro F1-Score:          {f1_m * 100.0:.2f}%")
    print("-" * 70)
    print(" Per-Class Metrics:")
    print(f"  • FAKE (Class 0): Precision {prec_classes[0]*100.0:.2f}% | Recall {rec_classes[0]*100.0:.2f}% | F1 {f1_classes[0]*100.0:.2f}% (Support: {support_classes[0]})")
    print(f"  • REAL (Class 1): Precision {prec_classes[1]*100.0:.2f}% | Recall {rec_classes[1]*100.0:.2f}% | F1 {f1_classes[1]*100.0:.2f}% (Support: {support_classes[1]})")
    print("-" * 70)
    print(" Performance Breakdown by Category / Tier:")
    for tier, st in tier_summary.items():
        print(f"  • {tier.upper():<10}: {st['correct_samples']:3d} / {st['total_samples']:3d} correct ({st['accuracy_percent']:5.2f}%)")
    print("-" * 70)
    print(" Confusion Matrix:")
    print(f"  [TN (True Fake): {tn:3d}  |  FP (Fake misclassified as Real): {fp:3d}]")
    print(f"  [FN (Real misclassified as Fake): {fn:3d}  |  TP (True Real): {tp:3d}]")
    print("=" * 70 + "\n")

    return report_payload


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate EfficientNet-B0 baseline checkpoint on benchmark test set."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to trained checkpoint.",
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=DEFAULT_TEST_DIR,
        help="Path to test set root (containing fake/ and real/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to export evaluation metrics and plots.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Inference batch size.",
    )
    args = parser.parse_args()

    run_baseline_evaluation(
        checkpoint_path=args.checkpoint,
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
