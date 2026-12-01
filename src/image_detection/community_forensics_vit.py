"""
Community Forensics ViT Detector (CVPR 2025).

Integrates the official Vision Transformer (ViT-Small) from
buildborderless/CommunityForensics-DeepfakeDet-ViT trained on 2.7M samples
across 4,803 generators for deepfake and generative image detection.

Architecture & Preprocessing:
- Architecture: ViT-Small (patch 16, image_size 384x384, 6 attention heads, intermediate_size 1536)
- Preprocessing: CLIP-style normalization (mean=[0.4815, 0.4578, 0.4082], std=[0.2686, 0.2613, 0.2758])
  Shortest-edge resize to 440, followed by center-crop to 384x384.
- Output: Single-unit logit, sigmoid activation produces probability of FAKE.
  prob_fake = sigmoid(logit)
  prob_real = 1.0 - prob_fake
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, ViTForImageClassification

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_COMMUNITY_VIT_CACHE = PROJECT_ROOT / "models" / "community_forensics"
REPO_ID = "buildborderless/CommunityForensics-DeepfakeDet-ViT"
MODEL_REVISION = "ac6ee457bea904a373065754107451793b56db00"
IMAGE_HEAD_PATH = PROJECT_ROOT / "models" / "image_classifier.npz"


def visible_rgb(image: Image.Image) -> Image.Image:
    """Use a white background for transparent pixels in uploads and training images."""
    if "A" in image.getbands() or "transparency" in image.info:
        foreground = image.convert("RGBA")
        result = Image.new("RGB", foreground.size, "white")
        result.paste(foreground, mask=foreground.getchannel("A"))
        return result
    return image.convert("RGB")


class CommunityForensicsViTDetector:
    """Standalone inference module for Community Forensics ViT-Small detector."""

    def __init__(
        self,
        model_name_or_path: str = REPO_ID,
        device: Optional[Union[str, torch.device]] = None,
        cache_dir: Optional[Union[str, Path]] = DEFAULT_COMMUNITY_VIT_CACHE,
        local_files_only: bool = False,
    ):
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_COMMUNITY_VIT_CACHE
        self.model_name_or_path = model_name_or_path
        self.local_files_only = local_files_only

        logger.info(
            "Initializing CommunityForensicsViTDetector on %s (cache: %s)...",
            self.device,
            self.cache_dir,
        )

        options = {"cache_dir": str(self.cache_dir), "local_files_only": local_files_only}
        if model_name_or_path == REPO_ID:
            options["revision"] = MODEL_REVISION
        if not local_files_only and self.cache_dir.exists():
            try:
                offline = {**options, "local_files_only": True}
                self.processor = AutoImageProcessor.from_pretrained(model_name_or_path, **offline)
                self.model = ViTForImageClassification.from_pretrained(model_name_or_path, **offline)
            except OSError:
                os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
                self.processor = AutoImageProcessor.from_pretrained(model_name_or_path, **options)
                self.model = ViTForImageClassification.from_pretrained(model_name_or_path, **options)
        else:
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            self.processor = AutoImageProcessor.from_pretrained(model_name_or_path, **options)
            self.model = ViTForImageClassification.from_pretrained(model_name_or_path, **options)
        self.image_head = None
        self.rvf10k_indices = None
        self.context_head = None
        self.context_family_indices = None

        self.model.to(self.device)
        self.model.eval()
        logger.info("CommunityForensicsViTDetector loaded successfully.")

    def load_image_head(self, path: Path = IMAGE_HEAD_PATH) -> None:
        self.image_head, self.rvf10k_indices = self._read_head(path)

    def load_context_head(self, path: Path = IMAGE_HEAD_PATH, prefix: str = "") -> None:
        self.context_head, self.context_family_indices = self._read_head(path, prefix)

    def _read_head(self, path: Path, prefix: str = ""):
        with np.load(path, allow_pickle=False) as head:
            if head[prefix + "backbone"].item() != REPO_ID or head[prefix + "revision"].item() != MODEL_REVISION:
                raise ValueError("The image classifier requires a different Community Forensics checkpoint.")
            weights = torch.tensor(head[prefix + "weights"], device=self.device, dtype=torch.float32)
            bias = torch.tensor(head[prefix + "bias"], device=self.device, dtype=torch.float32)
            fake_groups = torch.tensor(head[prefix + "fake_groups"], device=self.device, dtype=torch.bool)
            groups = head[prefix + "source_groups"].tolist() if prefix + "source_groups" in head else []
        # Each source has a linear output for the full frame and optionally the face crop.
        if weights.ndim == 2 and bias.ndim == 1:
            weights, bias = weights.unsqueeze(1), bias.unsqueeze(1)
        if (weights.ndim != 3 or weights.shape[1] not in (1, 2)
                or weights.shape[2] != self.model.config.hidden_size or weights.shape[:2] != bias.shape
                or fake_groups.shape != (len(bias),) or not fake_groups.any() or fake_groups.all()
                or not weights.isfinite().all() or not bias.isfinite().all()):
            raise ValueError("Invalid image classifier weights.")
        family = ("0|rvf10k_photo", "1|rvf10k_stylegan")
        indices = [groups.index(name) for name in family] if all(name in groups for name in family) else None
        return (weights, bias, fake_groups), indices

    @staticmethod
    def _score_head(head, family_indices, features, scope):
        weights, bias, fake_groups = head
        views = min(features.shape[0], weights.shape[1])
        logits = (weights[:, :views] * features[:views]).sum(dim=2) + bias[:, :views]
        groups = torch.softmax(logits.sum(dim=1), dim=0)
        fake = groups[fake_groups].sum().clamp(0, 1).item()
        if not np.isfinite(fake):
            return None
        result = {"loaded": True, "input_scope": scope, "label": "FAKE" if fake >= 0.5 else "REAL",
                  "score": max(fake, 1 - fake), "probabilities": {"FAKE": fake, "REAL": 1 - fake}}
        if family_indices is not None:
            photo, gan = groups[family_indices].tolist()
            result["rvf10k_scores"] = {"photo": photo, "stylegan": gan}
        return result

    @torch.inference_mode()
    def image_features(self, images: list[Image.Image]) -> torch.Tensor:
        """Final CLS embeddings shared by the pretrained and fitted classification heads."""
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
        return self.model.vit(pixels).last_hidden_state[:, 0]

    def predict(
        self,
        image: Union[Image.Image, np.ndarray],
        *,
        face_crop: Optional[Image.Image] = None,
        portrait_context: Optional[Union[Image.Image, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        """
        Classify a facial crop or image.

        Args:
            image: PIL image or an OpenCV grayscale, BGR or BGRA array.
            face_crop: Largest usable SCRFD crop, when available.
            portrait_context: Portrait frame or its precomputed embedding, shared across face crops.

        Returns:
            Dict containing label, uncalibrated score, probabilities, and raw logit.
        """
        if isinstance(image, np.ndarray):
            if image.size == 0:
                raise ValueError("Input image array is empty.")
            if image.ndim == 3 and image.shape[2] == 3:
                image_rgb = image[:, :, ::-1]
            elif image.ndim == 3 and image.shape[2] == 4:
                image_rgb = image[:, :, [2, 1, 0, 3]]
            elif image.ndim == 2:
                image_rgb = image
            else:
                raise ValueError(f"Unsupported image array shape: {image.shape}")
            pil_img = visible_rgb(Image.fromarray(image_rgb))
        elif isinstance(image, Image.Image):
            pil_img = visible_rgb(image)
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        with torch.inference_mode():
            views = [pil_img]
            if face_crop is not None and self.image_head is not None and self.image_head[0].shape[1] == 2:
                views.append(visible_rgb(face_crop))
            if self.context_head is not None and isinstance(portrait_context, Image.Image):
                views.append(visible_rgb(portrait_context))
            features = self.image_features(views)
            logit = self.model.classifier(features[:1])[0, 0]
            raw_logit = logit.item()
            prob_fake = torch.sigmoid(logit).item()

        prob_real = 1.0 - prob_fake
        label = "FAKE" if prob_fake >= 0.5 else "REAL"
        score = max(prob_fake, prob_real)

        result = {
            "label": label,
            "score": round(score, 4),
            "probabilities": {
                "REAL": round(prob_real, 4),
                "FAKE": round(prob_fake, 4),
            },
            "raw_logits": {
                "logit": round(raw_logit, 4),
            },
            "loaded": True,
            "preprocessing": "CLIP normalization, shortest-edge 440, center crop 384x384",
        }
        if self.image_head is not None:
            scope = "face" if self.context_head is not None else "image"
            result["authenticity"] = self._score_head(self.image_head, self.rvf10k_indices, features, scope)
        if self.context_head is not None:
            # The head was fitted on [frame, face]. Each crop is paired with its own upload.
            context = portrait_context if isinstance(portrait_context, torch.Tensor) else features[-1:]
            pair = torch.cat((context, features[:1]))
            scope = "image_and_face" if portrait_context is not None else "face"
            result["portrait_context"] = self._score_head(self.context_head, self.context_family_indices, pair, scope)
        return result
