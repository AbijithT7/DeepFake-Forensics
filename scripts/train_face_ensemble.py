"""Fit a crop classifier on training faces and combine detector scores on validation faces."""

import argparse
import csv
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.image_detection.face_ensemble import FACE_ENSEMBLE_PATH, SCORE_KEYS, score_features
from src.image_detection.community_forensics_vit import IMAGE_HEAD_PATH, MODEL_REVISION, REPO_ID
from src.image_detection.inference import DeepFakeInferenceEngine, largest_usable_face
from scripts.train_image_classifier import jpeg_view, sample_weights


def checked_image(folder, row):
    image = (folder / row["path"]).read_bytes()
    if hashlib.sha256(image).hexdigest() != row["sha256"]:
        raise ValueError(f"Image checksum mismatch for {row['path']}")
    return image


def training_crops(engine, folder, rows):
    for start in range(0, len(rows), 8):
        crops, examples = [], []
        for row in rows[start:start + 8]:
            bgr, _ = engine.validate_and_read_image(checked_image(folder, row))
            face = largest_usable_face(engine.detect_and_crop_faces(bgr))
            if face is not None:
                crops.append(face.crop_pil)
                examples.append(row)
        if crops:
            with torch.inference_mode():
                features = engine.community_vit_model.image_features(crops + [jpeg_view(crop) for crop in crops])
            original, compressed = np.split(features.cpu().numpy(), 2)
            yield from zip(examples, np.stack((original, compressed), axis=1))


def fit_crop_head(examples):
    rows, views = zip(*examples)
    source = np.repeat([row["source"] for row in rows], 2)
    labels = np.repeat([{"REAL": 0, "FAKE": 1}[row["label"]] for row in rows], 2)
    groups = [f"{label}|{name}" for label, name in zip(labels, source)]
    model = LogisticRegression(C=0.1, max_iter=1000)
    model.fit(np.concatenate(views), groups, sample_weight=sample_weights(labels, source))
    weights, bias = model.coef_, model.intercept_
    if len(weights) == 1:
        weights = np.vstack((np.zeros_like(weights), weights))
        bias = np.r_[0., bias]
    return dict(backbone=REPO_ID, revision=MODEL_REVISION, source_groups=model.classes_,
                weights=weights.astype(np.float32), bias=bias.astype(np.float32),
                fake_groups=np.char.startswith(model.classes_, "1|"))


def collect_scores(engine, folder, rows):
    for row in rows:
        result = engine.predict_image(checked_image(folder, row))
        # Use unambiguous face labels for the combiner, and keep rejected crops out of fitting.
        if result.faces_detected != 1 or result.final_prediction.reason == "no_usable_face":
            continue
        scores = (result.predictions[0].fusion or {}).get("input_scores", {})
        if set(scores) != set(SCORE_KEYS):
            raise RuntimeError(f"Missing detector scores for {row['path']}")
        yield {**scores, "label": row["label"]}


def fit(rows):
    rows = list(rows)
    labels = np.array([{"REAL": 0, "FAKE": 1}[row["label"]] for row in rows])
    scores = np.array([[float(row[key]) for key in SCORE_KEYS] for row in rows])
    if set(labels) != {0, 1} or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Fitting requires finite detector scores for both real and fake faces.")
    model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
    model.fit(score_features(scores), labels)
    return dict(score_keys=SCORE_KEYS, ensemble_weights=model.coef_[0], ensemble_intercept=model.intercept_[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, nargs="?", default=FACE_ENSEMBLE_PATH)
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] in ("train", "val")]
    if len({row["sha256"] for row in rows}) != len(rows):
        raise ValueError("Duplicate image hashes in the training and validation manifest.")
    engine = DeepFakeInferenceEngine(load_router=False, shadow_mode=False)
    if engine.active_engine != "face_ensemble":
        raise ValueError("Select VERDICT_ENGINE=face_ensemble to extract the deployed face features.")
    train = [row for row in rows if row["split"] == "train"]
    val = [row for row in rows if row["split"] == "val"]
    head = fit_crop_head(training_crops(engine, args.manifest.parent, train))
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "face_ensemble.npz"
        np.savez_compressed(stage, **head)
        engine.community_vit_model.load_image_head(stage)
        engine.community_vit_model.load_context_head()
        stack = fit(collect_scores(engine, args.manifest.parent, val))
        with np.load(IMAGE_HEAD_PATH, allow_pickle=False) as context:
            context_arrays = {"context_" + key: context[key] for key in context.files}
        np.savez_compressed(stage, **head, **stack, **context_arrays)
        stage.replace(args.output)
