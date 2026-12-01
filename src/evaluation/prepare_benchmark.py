"""
Benchmark Dataset Preparation Module for DeepFake Forensics.

Prepares reproducible train (70%), validation (15%), and test (15%) splits
from the Kaggle Real and Fake Face Detection dataset (datasets/real_and_fake_face/).
Saves the organized directory structure under datasets/benchmark/ and exports
split metadata.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import shutil
import sys
from typing import Any, Dict, List, Tuple
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "datasets" / "real_and_fake_face"
DEFAULT_BENCHMARK_DIR = PROJECT_ROOT / "datasets" / "benchmark"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "datasets" / "metadata.csv"
DEFAULT_SEED = 42


def get_fake_tier(filename: str) -> str:
    """Extract tier ('easy', 'mid', 'hard') from fake filename."""
    name_lower = filename.lower()
    if name_lower.startswith("easy_"):
        return "easy"
    if name_lower.startswith("mid_"):
        return "mid"
    if name_lower.startswith("hard_"):
        return "hard"
    return "unknown_fake"


def partition_list(
    items: List[Any],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Tuple[List[Any], List[Any], List[Any]]:
    """
    Split a list into train, validation, and test subsets based on ratios.
    Guarantees sum(lengths) == len(items).
    """
    n = len(items)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    # Test gets the remainder to guarantee exact total
    n_test = n - n_train - n_val

    train_subset = items[:n_train]
    val_subset = items[n_train:n_train + n_val]
    test_subset = items[n_train + n_val:]

    return train_subset, val_subset, test_subset


def prepare_benchmark_splits(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    output_dir: Path = DEFAULT_BENCHMARK_DIR,
    metadata_csv: Path = DEFAULT_METADATA_PATH,
    seed: int = DEFAULT_SEED,
    copy_files: bool = True,
) -> Dict[str, Any]:
    """
    Prepare stratified 70/15/15 train/val/test splits and save to output_dir.
    """
    print("\n" + "=" * 60)
    print(" PREPARING BENCHMARK DATASET SPLITS (70% / 15% / 15%)")
    print(f" Random Seed: {seed}")
    print(f" Source Directory: {source_dir}")
    print(f" Target Directory: {output_dir}")
    print("=" * 60)

    rng = random.Random(seed)

    # 1. Discover all source files
    real_dir = source_dir / "training_real"
    fake_dir = source_dir / "training_fake"

    if not real_dir.is_dir() or not fake_dir.is_dir():
        raise FileNotFoundError(f"Source directories not found at: {source_dir}")

    real_files = sorted([p for p in real_dir.glob("*.jpg") if p.is_file()])
    fake_files = sorted([p for p in fake_dir.glob("*.jpg") if p.is_file()])

    print(f"\n[INFO] Found {len(real_files)} REAL images and {len(fake_files)} FAKE images.")

    # 2. Stratified grouping
    # Real images
    shuffled_real = list(real_files)
    rng.shuffle(shuffled_real)
    train_real, val_real, test_real = partition_list(shuffled_real, 0.70, 0.15)

    # Fake images - stratified by tier (easy, mid, hard)
    fakes_by_tier = defaultdict(list)
    for p in fake_files:
        fakes_by_tier[get_fake_tier(p.name)].append(p)

    train_fake: List[Path] = []
    val_fake: List[Path] = []
    test_fake: List[Path] = []

    for tier, tier_files in sorted(fakes_by_tier.items()):
        shuffled_tier = list(tier_files)
        rng.shuffle(shuffled_tier)
        t_tr, t_v, t_te = partition_list(shuffled_tier, 0.70, 0.15)
        train_fake.extend(t_tr)
        val_fake.extend(t_v)
        test_fake.extend(t_te)
        print(f"  Tier '{tier}': {len(tier_files)} total -> {len(t_tr)} train, {len(t_v)} val, {len(t_te)} test")

    # Sort each split deterministically for metadata reproducibility
    split_assignments = [
        ("train", "real", sorted(train_real)),
        ("train", "fake", sorted(train_fake)),
        ("valid", "real", sorted(val_real)),
        ("valid", "fake", sorted(val_fake)),
        ("test", "real", sorted(test_real)),
        ("test", "fake", sorted(test_fake)),
    ]

    # Summary counts
    summary = {
        "train": {
            "real": len(train_real),
            "fake": len(train_fake),
            "total": len(train_real) + len(train_fake),
        },
        "valid": {
            "real": len(val_real),
            "fake": len(val_fake),
            "total": len(val_real) + len(val_fake),
        },
        "test": {
            "real": len(test_real),
            "fake": len(test_fake),
            "total": len(test_real) + len(test_fake),
        },
        "overall": {
            "total_images": len(real_files) + len(fake_files),
            "seed": seed,
            "train_percent": round(100.0 * (len(train_real) + len(train_fake)) / (len(real_files) + len(fake_files)), 2),
            "valid_percent": round(100.0 * (len(val_real) + len(val_fake)) / (len(real_files) + len(fake_files)), 2),
            "test_percent": round(100.0 * (len(test_real) + len(test_fake)) / (len(real_files) + len(fake_files)), 2),
        },
    }

    print("\n[INFO] Split Distribution Summary:")
    print(f"  Train: {summary['train']['total']:4d} images ({summary['train']['real']} REAL, {summary['train']['fake']} FAKE) [{summary['overall']['train_percent']}%]")
    print(f"  Valid: {summary['valid']['total']:4d} images ({summary['valid']['real']} REAL, {summary['valid']['fake']} FAKE) [{summary['overall']['valid_percent']}%]")
    print(f"  Test:  {summary['test']['total']:4d} images ({summary['test']['real']} REAL, {summary['test']['fake']} FAKE) [{summary['overall']['test_percent']}%]")
    print(f"  Total: {summary['overall']['total_images']:4d} images")

    # 3. Copy files to datasets/benchmark/
    records: List[Dict[str, Any]] = []

    if copy_files:
        print(f"\n[INFO] Copying files into benchmark structure at: {output_dir}")
        for split_name, class_folder, file_list in split_assignments:
            target_subfolder = output_dir / split_name / class_folder
            target_subfolder.mkdir(parents=True, exist_ok=True)

            canonical_class_label = "REAL" if class_folder == "real" else "FAKE"

            for src_p in file_list:
                dst_p = target_subfolder / src_p.name
                if not dst_p.exists():
                    shutil.copy2(src_p, dst_p)

                # Record metadata
                subtier = "real" if class_folder == "real" else get_fake_tier(src_p.name)
                records.append({
                    "filename": src_p.name,
                    "class_label": canonical_class_label,
                    "label": canonical_class_label,
                    "split": split_name,
                    "category": subtier,
                    "dimensions": "600x600",
                    "image_format": "JPEG",
                    "width": 600,
                    "height": 600,
                    "benchmark_path": str(dst_p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "source_path": str(src_p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "source": "Kaggle Real and Fake Face Detection",
                })

        # Also create val junction/symlink alias to valid if feasible
        val_alias_dir = output_dir / "val"
        valid_dir = output_dir / "valid"
        if not val_alias_dir.exists() and valid_dir.exists():
            try:
                import subprocess
                subprocess.run(
                    ["cmd", "/c", f'mklink /J "{val_alias_dir}" "{valid_dir}"'],
                    check=True,
                    capture_output=True,
                )
                print(f"[INFO] Created directory junction: {val_alias_dir} -> valid")
            except Exception as e:
                print(f"[NOTE] Optional val junction creation skipped: {e}")

        # 4. Save benchmark metadata CSV
        benchmark_csv_path = output_dir / "benchmark_splits.csv"
        if records:
            with open(benchmark_csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
                writer.writeheader()
                writer.writerows(records)
            print(f"[INFO] Benchmark split metadata saved to: {benchmark_csv_path}")

        # 5. Save summary JSON
        summary_json_path = output_dir / "split_summary.json"
        with open(summary_json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[INFO] Split summary JSON saved to: {summary_json_path}")

        # 6. Verification: Check all copied files
        print("\n[INFO] Verifying copied benchmark files...")
        copied_files = list(output_dir.glob("*/*/*.jpg"))
        # Exclude junction/alias files if val exists
        copied_files_canonical = [p for p in copied_files if "val" not in p.parts or "valid" in p.parts]
        print(f"  Verified {len(copied_files_canonical)} canonical image files exist under {output_dir}")

        # Check random sampling to ensure PIL opens properly
        sample_indices = [0, len(copied_files_canonical) // 2, -1]
        for idx in sample_indices:
            p = copied_files_canonical[idx]
            with Image.open(p) as img:
                img.verify()

        print("  All sampled images verified intact and valid.")

    print("\n" + "=" * 60)
    print(" BENCHMARK DATASET PREPARATION COMPLETE")
    print("=" * 60 + "\n")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Prepare reproducible 70/15/15 benchmark splits for DeepFake Forensics."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="Path to source real_and_fake_face directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Path to benchmark destination directory.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for deterministic splitting.",
    )
    parser.add_argument(
        "--no-copy",
        action="store_true",
        help="Dry run without copying files.",
    )
    args = parser.parse_args()

    prepare_benchmark_splits(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        copy_files=not args.no_copy,
    )


if __name__ == "__main__":
    main()
