"""Fit the production whole-image head from a CSV with path,label,split,source.

Paths are relative to the manifest or absolute. Use disjoint train/val images
and REAL/FAKE labels. Keep an independent test set for end-to-end evaluation.
"""
import argparse
import csv
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.image_detection.community_forensics_vit import (
    CommunityForensicsViTDetector, MODEL_REVISION, REPO_ID,
)
from src.image_detection.inference import DeepFakeInferenceEngine, largest_usable_face


def jpeg_view(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=80)
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("RGB")


def extract(detector, paths):
    pipeline = DeepFakeInferenceEngine(auto_load=False)
    batches = []
    for start in range(0, len(paths), 8):
        originals, crops, crop_rows = [], [], []
        for path in paths[start:start + 8]:
            bgr, image = pipeline.validate_and_read_image(path)
            face = largest_usable_face(pipeline.detect_and_crop_faces(bgr))
            if face is not None:
                crop_rows.append(len(originals))
                crops.append(face.crop_pil)
            originals.append(image)
        images = originals + crops
        paired_views = []
        for view in (images, [jpeg_view(im) for im in images]):
            with torch.inference_mode():
                features = detector.image_features(view)
                logits = detector.model.classifier(features)
                values = torch.cat((features, logits), dim=1).cpu().numpy()
            full = values[:len(originals)]
            face_values = np.zeros_like(full)
            face_values[crop_rows] = values[len(originals):]
            paired_views.append(np.concatenate((full, face_values), axis=1))
        batches.append(np.stack(paired_views, axis=1))
    return np.concatenate(batches)


def sample_weights(labels, sources):
    """Give both classes equal weight and balance the sources within each class."""
    weights = np.empty(len(labels))
    for label in (0, 1):
        names = np.unique(sources[labels == label])
        for name in names:
            mask = (labels == label) & (sources == name)
            weights[mask] = len(labels) / (2 * len(names) * mask.sum())
    return weights


def fit_head(features, labels, sources, splits, pretrained_weight, pretrained_bias):
    # Each original and its JPEG share a label, source and split.
    x = features.reshape(-1, features.shape[-1])
    y, source, split = (np.repeat(field, features.shape[1]) for field in (labels, sources, splits))
    train, val = split == "train", split == "val"
    for mask in (train, val):
        if set(y[mask]) != {0, 1}:
            raise ValueError("Training and validation must each include real and generated images.")
    weights = sample_weights(y[train], source[train])
    validation_weights = sample_weights(y[val], source[val])
    # A swap and a fully generated scene can occupy different parts of the
    # feature space. Learn one linear output per source within each class.
    groups = np.array([f"{int(label)}|{name}" for label, name in zip(y, source)])
    best_accuracy = -1
    for c in (0.001, 0.01, 0.1, 1.0):
        model = LogisticRegression(C=c, max_iter=1000)
        model.fit(x[train], groups[train], sample_weight=weights)
        fake_groups = np.char.startswith(model.classes_, "1|")
        fake = model.predict_proba(x[val])[:, fake_groups].sum(axis=1)
        correct = ((y[val] == 1) & (fake >= 0.60)) | ((y[val] == 0) & (fake <= 0.40))
        accuracy = np.average(correct, weights=validation_weights)
        print(f"C={c:g} validation strict accuracy (class/source balanced) {accuracy:.4f}")
        if accuracy > best_accuracy:
            best, best_accuracy = model, accuracy

    # Fold the pretrained logit into each view's linear output. Keep the face
    # bias separate so a missing crop contributes exactly zero at inference.
    coef, bias = best.coef_, best.intercept_
    if len(coef) == 1:  # sklearn stores only the positive logit for two groups.
        coef = np.vstack([np.zeros_like(coef), coef])
        bias = np.concatenate([[0.0], bias])
    coef = coef.reshape(len(bias), 2, len(pretrained_weight) + 1)
    logit_weights = coef[:, :, -1]
    view_bias = logit_weights * pretrained_bias
    view_bias[:, 0] += bias
    return {
        "backbone": REPO_ID,
        "revision": MODEL_REVISION,
        "source_groups": best.classes_,
        "weights": (coef[:, :, :-1] + logit_weights[:, :, None] * pretrained_weight).astype(np.float32),
        "bias": view_bias.astype(np.float32),
        "fake_groups": np.char.startswith(best.classes_, "1|"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] in ("train", "val")]
    if not rows:
        raise ValueError("No training or validation images in the manifest.")
    paths = [(args.manifest.parent / r["path"]).resolve() for r in rows]
    seen = set()
    for path, row in zip(paths, rows):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if row.get("sha256") and digest != row["sha256"]:
            raise ValueError(f"Image checksum mismatch for {path}")
        if digest in seen:
            raise ValueError(f"Duplicate training or validation image: {path}")
        seen.add(digest)
    labels = np.array([{"REAL": 0, "FAKE": 1}[r["label"]] for r in rows])
    detector = CommunityForensicsViTDetector(local_files_only=True)
    linear = detector.model.classifier
    head = fit_head(extract(detector, paths), labels, np.array([r["source"] for r in rows]),
                    np.array([r["split"] for r in rows]), linear.weight[0].detach().cpu().numpy(), linear.bias.item())
    with args.output.open("wb") as stream:
        np.savez_compressed(stream, **head)


if __name__ == "__main__":
    main()
