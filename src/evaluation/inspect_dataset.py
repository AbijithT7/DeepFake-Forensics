"""
Dataset Inspection and Validation for DeepFake Forensics.

Scans datasets/real_and_fake_face (training_real and training_fake), verifies image
integrity, extracts dimension, format, and metadata, and exports datasets/metadata.csv.
"""

from collections import Counter
import csv
from pathlib import Path
from PIL import Image, UnidentifiedImageError

BASE = Path("datasets/real_and_fake_face")

FOLDERS = {
    "REAL": BASE / "training_real",
    "FAKE": BASE / "training_fake",
}

records = []
extensions = Counter()
dimensions = Counter()
formats = Counter()
invalid = []

print("\n========== DATASET INSPECTION ==========\n")

for label, folder in FOLDERS.items():
    if not folder.is_dir():
        print(f"[WARN] Folder not found: {folder}")
        continue

    images = sorted(p for p in folder.rglob("*") if p.is_file())
    valid_count = 0

    for path in images:
        extensions[path.suffix.lower()] += 1

        try:
            # 1. Structural header validation
            with Image.open(path) as img:
                img.verify()

            # 2. Pixel-level decoding & attribute extraction
            with Image.open(path) as img:
                img.load()
                width, height = img.size
                img_format = img.format or path.suffix.lstrip(".").upper()

            dimensions[(width, height)] += 1
            formats[img_format] += 1

            records.append({
                "filename": path.name,
                "class_label": label,
                "label": label,
                "dimensions": f"{width}x{height}",
                "image_format": img_format,
                "width": width,
                "height": height,
                "format": img_format,
                "path": str(path).replace("\\", "/"),
                "source": "Kaggle Real and Fake Face Detection",
            })

            valid_count += 1

        except (OSError, UnidentifiedImageError, ValueError) as error:
            invalid.append((str(path), str(error)))

    print(f"{label}: {valid_count} valid images")

print(f"\nTotal valid: {len(records)}")
print(f"Invalid / Corrupted: {len(invalid)}")
if invalid:
    for inv_path, err in invalid[:10]:
        print(f"  - {inv_path}: {err}")

print("\nImage extensions:")
for extension, count in sorted(extensions.items()):
    print(f"  {extension}: {count}")

print("\nImage formats:")
for fmt, count in sorted(formats.items()):
    print(f"  {fmt}: {count}")

print("\nImage dimensions:")
for dimension, count in dimensions.most_common():
    print(f"  {dimension[0]}x{dimension[1]}: {count}")

if records:
    output = Path("datasets/metadata.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(f"\nMetadata saved: {output} ({len(records)} rows)")

print("\n========== INSPECTION COMPLETE ==========\n")
