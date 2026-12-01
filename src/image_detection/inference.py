"""Unified deepfake image inference engine.

Consolidates SCRFD-500M face detection, CommunityForensics-ViT
(calibrated portrait_context and face authenticity heads + raw ViT head),
and EfficientNet-B0 (StyleGAN/RVF10K corroboration and Grad-CAM) into one
deterministic forensic pipeline.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from io import BytesIO
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import uuid

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
import torch.nn.functional as F

from .community_forensics_vit import (
    DEFAULT_COMMUNITY_VIT_CACHE,
    IMAGE_HEAD_PATH,
    CommunityForensicsViTDetector,
    visible_rgb,
)
from .efficientnet_model import CLASS_NAMES, DeepfakeEfficientNetB0, get_eval_transform
from .face_detector import (
    DEFAULT_CONTEXT_MARGIN,
    SCRFDFaceDetector,
    crop_face_with_controlled_margin,
    validate_face_quality,
)
from .face_ensemble import FACE_ENSEMBLE_PATH, FaceEnsemble, SCORE_KEYS
from .predict_efficientnet import load_efficientnet_model

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
VERDICT_CONFIG_PATH = Path(__file__).resolve().parent / "verdict_config.json"

DEFAULT_UNCERTAINTY_THRESHOLD = 0.60
FACE_AGREEMENT_THRESHOLD = 0.50
STYLEGAN_OVERRIDE_THRESHOLD = 0.95
STYLEGAN_VETO_THRESHOLD = 0.05
MAX_DECODED_PIXELS = 40_000_000
CUTOUT_ALPHA_FRACTION = 0.05
CUTOUT_BORDER_FRACTION = 0.65

MODEL_PATHS = {
    "face_detector": MODELS_DIR / "scrfd_500m.onnx",
    "efficientnet": MODELS_DIR / "efficientnet_b0_best.pth",
    "community_vit": DEFAULT_COMMUNITY_VIT_CACHE,
    "image_head": IMAGE_HEAD_PATH,
    "face_ensemble": FACE_ENSEMBLE_PATH,
}


class InvalidImageError(ValueError):
    """Raised when image bytes or paths cannot be safely decoded."""


class ImageTooLargeError(InvalidImageError):
    """Raised when decoded pixel count exceeds MAX_DECODED_PIXELS."""


def detect_execution_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Resolve explicit device or auto-select CUDA when available."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_verdict_config(config_path: Union[str, Path] = VERDICT_CONFIG_PATH) -> Dict[str, Any]:
    defaults: Dict[str, Any] = {
        "engine": "unified_forensics",
        "uncertainty_threshold": DEFAULT_UNCERTAINTY_THRESHOLD,
        "face_agreement_threshold": FACE_AGREEMENT_THRESHOLD,
        "stylegan_override_threshold": STYLEGAN_OVERRIDE_THRESHOLD,
        "stylegan_veto_threshold": STYLEGAN_VETO_THRESHOLD,
    }
    path = Path(config_path)
    if not path.exists():
        return defaults
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            defaults.update(loaded)
    except Exception as exc:
        logger.warning("Failed to parse %s (%s); using defaults.", path, exc)
    return defaults


def _encode_data_url_jpeg(image_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _encode_data_url_jpeg_rgb(image_rgb: np.ndarray) -> str:
    return _encode_data_url_jpeg(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def _pil_from_bgr(image_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))


def _is_cutout_image(raw_img: Image.Image, rgb_img: Image.Image) -> bool:
    """Detect alpha-transparent or uniform-border cutouts lacking natural background."""
    if raw_img.mode in ("RGBA", "LA") or (raw_img.mode == "P" and "transparency" in raw_img.info):
        alpha = np.asarray(raw_img.convert("RGBA").getchannel("A"))
        if alpha.size > 0 and float(np.mean(alpha < 128)) >= CUTOUT_ALPHA_FRACTION:
            return True

    rgb = np.asarray(rgb_img)
    if rgb.ndim != 3 or rgb.shape[0] < 16 or rgb.shape[1] < 16:
        return False
    border = np.concatenate(
        [rgb[0, :, :], rgb[-1, :, :], rgb[1:-1, 0, :], rgb[1:-1, -1, :]],
        axis=0,
    ).astype(np.float32)
    median_color = np.median(border, axis=0)
    close_fraction = float(np.mean(np.max(np.abs(border - median_color), axis=1) <= 6.0))
    return close_fraction >= CUTOUT_BORDER_FRACTION and float(np.std(border)) <= 4.0


def _fake_score(entry: Optional[Dict[str, Any]]) -> Optional[float]:
    if not isinstance(entry, dict) or entry.get("status") == "unavailable":
        return None
    if "fake_probability" in entry and entry["fake_probability"] is not None:
        return float(min(1.0, max(0.0, entry["fake_probability"])))
    probs = entry.get("probabilities")
    if isinstance(probs, dict) and probs.get("FAKE") is not None:
        return float(min(1.0, max(0.0, probs["FAKE"])))
    label = entry.get("label")
    score = entry.get("score")
    if score is not None:
        if label == "FAKE":
            return float(min(1.0, max(0.0, score)))
        if label == "REAL":
            return float(min(1.0, max(0.0, 1.0 - score)))
    return None


def _build_model_entry(fake_prob: float, threshold: float = 0.50, **extra: Any) -> Dict[str, Any]:
    fake_p = float(min(1.0, max(0.0, fake_prob)))
    real_p = 1.0 - fake_p
    label = "FAKE" if fake_p >= threshold else "REAL"
    score = fake_p if label == "FAKE" else real_p
    entry: Dict[str, Any] = {
        "status": "ok",
        "label": label,
        "score": round(score, 4),
        "fake_probability": round(fake_p, 4),
        "real_probability": round(real_p, 4),
        "probabilities": {"FAKE": round(fake_p, 4), "REAL": round(real_p, 4)},
    }
    entry.update(extra)
    return entry


def _adjust_rvf10k_score(
    score: float,
    rvf10k_scores: Optional[Dict[str, float]],
    stylegan_score: float,
) -> float:
    """Replace the RVF10K photo/StyleGAN portion of a ViT head with EfficientNet-B0 evidence."""
    if not rvf10k_scores:
        return score
    photo = float(rvf10k_scores.get("photo", 0.0))
    stylegan = float(rvf10k_scores.get("stylegan", 0.0))
    adjusted = score - stylegan + stylegan_score * (photo + stylegan)
    return float(min(1.0, max(0.0, adjusted)))


def _score_to_verdict(
    fake_prob: float,
    threshold: float,
    reason_confident: str = "unified_forensic_score",
) -> Tuple[str, Optional[float], str]:
    winning = max(fake_prob, 1.0 - fake_prob)
    if fake_prob != 0.5 and winning >= threshold:
        return ("FAKE" if fake_prob > 0.5 else "REAL"), float(winning), reason_confident
    return "INCONCLUSIVE", None, "uncertain_face_score"


@dataclass
class FaceCropArtifact:
    face_id: int
    box: Tuple[int, int, int, int]
    crop_bgr: np.ndarray
    crop_pil: Image.Image
    detection_score: float
    is_usable: bool = True
    quality_reason: Optional[str] = None
    input_tensor: Optional[torch.Tensor] = None


@dataclass
class FacePrediction:
    face_id: int
    label: str
    score: Optional[float] = None
    score_type: str = "uncalibrated_model_score"
    box: Optional[List[int]] = None
    probabilities: Optional[Dict[str, float]] = None
    reason: Optional[str] = None
    face_crop_base64: Optional[str] = None
    gradcam_heatmap_base64: Optional[str] = None
    gradcam_overlay_base64: Optional[str] = None
    efficientnet: Optional[Dict[str, Any]] = None
    community_vit: Optional[Dict[str, Any]] = None
    authenticity: Optional[Dict[str, Any]] = None
    portrait_context: Optional[Dict[str, Any]] = None
    prediction_scope: str = "face"
    quality_reason: Optional[str] = None
    verdict_details: Optional[Dict[str, Any]] = None
    fusion: Optional[Dict[str, Any]] = None
    combined_result: Optional[Dict[str, Any]] = None
    verdict_source: Optional[str] = "unified_forensics"
    verdict_engine: Optional[str] = "unified_forensics"
    verdict_reason: Optional[str] = None
    available_scores: Optional[Dict[str, float]] = None
    unavailable_models: Optional[List[str]] = None
    crop_path: Optional[str] = None
    gradcam_path: Optional[str] = None

    @property
    def verdict(self) -> str:
        return self.label

    @property
    def confidence(self) -> Optional[float]:
        return self.score

    @property
    def bbox(self) -> Optional[List[int]]:
        return self.box

    @property
    def ensemble_result(self) -> Optional[Dict[str, Any]]:
        return self.combined_result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "face_id": self.face_id,
            "label": self.label,
            "score": None if self.score is None else round(float(self.score), 4),
            "score_type": self.score_type,
            "box": self.box,
            "probabilities": self.probabilities,
            "reason": self.reason,
            "face_crop_base64": self.face_crop_base64,
            "gradcam_heatmap_base64": self.gradcam_heatmap_base64,
            "gradcam_overlay_base64": self.gradcam_overlay_base64,
            "efficientnet": self.efficientnet,
            "community_vit": self.community_vit,
            "authenticity": self.authenticity,
            "portrait_context": self.portrait_context,
            "prediction_scope": self.prediction_scope,
            "quality_reason": self.quality_reason,
            "verdict_details": self.verdict_details,
            "fusion": self.fusion,
            "combined_result": self.combined_result,
            "verdict_source": self.verdict_source,
            "verdict_engine": self.verdict_engine,
            "verdict_reason": self.verdict_reason,
            "available_scores": self.available_scores,
            "unavailable_models": self.unavailable_models,
        }


@dataclass
class ImageInferenceResult:
    status: str
    faces_detected: int
    model_name: str
    checkpoint_path: str
    execution_device: str
    uncertainty_threshold: float
    message: str
    predictions: List[FacePrediction] = field(default_factory=list)
    final_prediction: Optional[FacePrediction] = None
    active_verdict_engine: str = "unified_forensics"
    verdict_source: str = "unified_forensics"
    verdict: Optional[str] = None
    verdict_reason: Optional[str] = None
    available_scores: Optional[Dict[str, float]] = None
    unavailable_models: Optional[List[str]] = None
    processing_time_ms: float = 0.0
    is_cutout: bool = False

    def __post_init__(self) -> None:
        if self.final_prediction is None:
            self.final_prediction = FacePrediction(
                face_id=0,
                label=self.verdict or ("NO_FACE" if self.faces_detected == 0 else "INCONCLUSIVE"),
                score=None,
                reason=self.verdict_reason,
                prediction_scope="image",
                verdict_source=self.verdict_source,
                verdict_engine=self.active_verdict_engine,
                verdict_reason=self.verdict_reason,
                available_scores=self.available_scores,
                unavailable_models=self.unavailable_models,
            )
        if self.verdict is None:
            self.verdict = self.final_prediction.label
        if self.verdict_reason is None:
            self.verdict_reason = self.final_prediction.verdict_reason or self.final_prediction.reason

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "faces_detected": self.faces_detected,
            "model_name": self.model_name,
            "execution_device": self.execution_device,
            "uncertainty_threshold": self.uncertainty_threshold,
            "message": self.message,
            "final_prediction": self.final_prediction.to_dict(),
            "predictions": [p.to_dict() for p in self.predictions],
            "verdict_source": self.verdict_source,
            "active_verdict_engine": self.active_verdict_engine,
            "verdict": self.verdict,
            "verdict_reason": self.verdict_reason,
            "available_scores": self.available_scores,
            "unavailable_models": self.unavailable_models,
        }


def is_face_usable(face: Union[FacePrediction, Dict[str, Any]]) -> bool:
    if isinstance(face, FacePrediction):
        return face.quality_reason is None
    if face.get("quality_reason") is not None:
        return False
    quality = face.get("quality")
    if isinstance(quality, dict) and quality.get("is_usable") is False:
        return False
    return True


def largest_usable_face(faces: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    usable = [f for f in faces if f.get("is_usable", True) and f.get("box")]
    if not usable:
        return None
    return max(usable, key=lambda f: max(0, f["box"][2]) * max(0, f["box"][3]))


def ensemble_face_result(
    models: Dict[str, Dict[str, Any]],
    ensemble: Optional[FaceEnsemble] = None,
    threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
    *,
    is_cutout: bool = False,
) -> Dict[str, Any]:
    """Compute a unified face verdict from CommunityForensics-ViT and EfficientNet-B0.

    - Adjusts the RVF10K StyleGAN/photo slice of `portrait_context` and `authenticity`
      whenever `efficientnet` is decisive (<= 0.05 or >= 0.95).
    - Evaluates `authenticity_full` and `community_vit_full` only on cutouts where natural
      background context is absent.
    - Uses `max` over calibrated evidence signals to avoid cross-model veto bugs on obvious fakes.
    """
    scores: Dict[str, float] = {}
    for key in (*SCORE_KEYS, "v4_image", "authenticity_full", "community_vit_full"):
        val = _fake_score(models.get(key))
        if val is not None:
            scores[key] = val

    inputs = scores.copy()
    eff = scores.get("efficientnet")
    if eff is not None and (eff <= STYLEGAN_VETO_THRESHOLD or eff >= STYLEGAN_OVERRIDE_THRESHOLD):
        for key in ("v4_image", "authenticity", "portrait_context", "authenticity_full"):
            if key in scores:
                family = (models.get(key) or {}).get("rvf10k_scores")
                inputs[key] = _adjust_rvf10k_score(scores[key], family, eff)

    candidate_keys = ["v4_image", "portrait_context", "authenticity", "community_vit"]
    if is_cutout:
        candidate_keys.extend(["authenticity_full", "community_vit_full"])

    candidates = [inputs[k] for k in candidate_keys if k in inputs]
    if eff is not None and eff >= STYLEGAN_OVERRIDE_THRESHOLD:
        candidates.append(eff)

    missing = [k for k in ("portrait_context", "authenticity", "community_vit", "efficientnet") if k not in scores]
    if not candidates:
        return {
            "label": "INCONCLUSIVE",
            "score": None,
            "reason": "forensic_models_unavailable",
            "fake_score": None,
            "available_scores": scores,
            "input_scores": inputs,
            "unavailable_models": missing,
            "threshold": threshold,
        }

    if ensemble is not None and all(k in scores for k in SCORE_KEYS):
        combined_fake = float(ensemble.predict_fake(inputs))
    else:
        combined_fake = float(max(candidates))

    label, score, reason = _score_to_verdict(combined_fake, threshold)
    return {
        "label": label,
        "score": score,
        "reason": reason,
        "fake_score": combined_fake,
        "available_scores": scores,
        "input_scores": inputs,
        "unavailable_models": missing,
        "threshold": threshold,
    }


def assess_face(
    models: Dict[str, Dict[str, Any]],
    uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
    is_cutout: bool = False,
    **_ignored: Any,
) -> Dict[str, Any]:
    res = ensemble_face_result(models, ensemble=None, threshold=uncertainty_threshold, is_cutout=is_cutout)
    fake_p = res["fake_score"]
    return {
        "label": res["label"],
        "score": res["score"],
        "probabilities": None if fake_p is None else {"FAKE": round(fake_p, 4), "REAL": round(1.0 - fake_p, 4)},
        "reason": None if res["label"] in ("REAL", "FAKE") else res["reason"],
        "verdict_reason": res["reason"],
        "available_scores": res["input_scores"],
        "unavailable_models": res["unavailable_models"],
        "combined_result": res,
    }


def fuse_model_predictions(
    eff_result: Optional[Union[Dict[str, Any], float]] = None,
    vit_result: Optional[Union[Dict[str, Any], float]] = None,
    uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
    *,
    models: Optional[Dict[str, Dict[str, Any]]] = None,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    thresh = float(uncertainty_threshold if threshold is None else threshold)
    if models is not None:
        return ensemble_face_result(models, ensemble=None, threshold=thresh)
    if isinstance(eff_result, dict) and isinstance(vit_result, dict):
        eff_label = eff_result.get("label")
        vit_label = vit_result.get("label")
        scores = [float(s) for s in (eff_result.get("score"), vit_result.get("score")) if s is not None]
        if eff_label in ("REAL", "FAKE") and vit_label in ("REAL", "FAKE") and eff_label != vit_label:
            return {
                "label": "INCONCLUSIVE",
                "score": min(scores) if scores else None,
                "reason": "model_disagreement",
            }
        min_score = min(scores) if scores else None
        if min_score is not None and min_score >= thresh and eff_label in ("REAL", "FAKE"):
            return {"label": eff_label, "score": min_score, "reason": "models_agree"}
        return {"label": "INCONCLUSIVE", "score": min_score, "reason": "low_confidence"}
    probs = [float(p) for p in (eff_result, vit_result) if isinstance(p, (int, float))]
    if not probs:
        return {"label": "INCONCLUSIVE", "confidence": None, "fake_probability": None, "reason": "no_scores"}
    fake = max(probs)
    label, conf, reason = _score_to_verdict(fake, thresh)
    return {
        "label": label,
        "confidence": conf,
        "fake_probability": fake,
        "real_probability": 1.0 - fake,
        "reason": reason,
    }


def compute_combined_result(
    models: Dict[str, Dict[str, Any]],
    threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
    is_cutout: bool = False,
) -> Dict[str, Any]:
    return ensemble_face_result(models, ensemble=None, threshold=threshold, is_cutout=is_cutout)


def aggregate_face_ensemble(
    predictions: Sequence[Union[FacePrediction, Dict[str, Any]]],
    faces_detected: Optional[int] = None,
    uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
) -> FacePrediction:
    """Aggregate detected face predictions into a single image-level FacePrediction."""
    total_detected = len(predictions) if faces_detected is None else int(faces_detected)
    if total_detected == 0:
        return FacePrediction(
            face_id=0,
            label="NO_FACE",
            score=None,
            reason="no_face_detected",
            prediction_scope="image",
            verdict_source="unified_forensics",
            verdict_engine="unified_forensics",
            verdict_reason="no_face_detected",
        )

    usable = [p for p in predictions if is_face_usable(p)]
    if not usable:
        return FacePrediction(
            face_id=0,
            label="INCONCLUSIVE",
            score=None,
            reason="no_usable_face",
            prediction_scope="image",
            verdict_source="unified_forensics",
            verdict_engine="unified_forensics",
            verdict_reason="no_usable_face",
        )

    def _get(obj: Union[FacePrediction, Dict[str, Any]], attr: str, default: Any = None) -> Any:
        return getattr(obj, attr, default) if isinstance(obj, FacePrediction) else obj.get(attr, default)

    fake_faces = [p for p in usable if _get(p, "label") == "FAKE"]
    real_faces = [p for p in usable if _get(p, "label") == "REAL"]
    inconclusive_faces = [p for p in usable if _get(p, "label") not in ("FAKE", "REAL")]

    if fake_faces:
        chosen = max(fake_faces, key=lambda p: float(_get(p, "score") or 0.0))
        label = "FAKE"
        score = _get(chosen, "score")
        reason = None
        verdict_reason = "fake_face_detected"
    elif inconclusive_faces:
        chosen = inconclusive_faces[0]
        label = "INCONCLUSIVE"
        score = None
        reason = _get(chosen, "reason") or "uncertain_face_score"
        verdict_reason = "uncertain_face_prediction"
    else:
        chosen = min(real_faces, key=lambda p: float(_get(p, "score") or 1.0))
        label = "REAL"
        score = _get(chosen, "score")
        reason = None
        verdict_reason = "all_faces_real"

    probs = _get(chosen, "probabilities")
    avail = _get(chosen, "available_scores")
    unavail = _get(chosen, "unavailable_models")
    chosen_id = _get(chosen, "face_id", 1)

    return FacePrediction(
        face_id=0,
        label=label,
        score=score,
        box=None,
        probabilities=probs,
        reason=reason,
        efficientnet=_get(chosen, "efficientnet"),
        community_vit=_get(chosen, "community_vit"),
        authenticity=_get(chosen, "authenticity"),
        portrait_context=_get(chosen, "portrait_context"),
        prediction_scope="image",
        verdict_details={"evidence_face_id": chosen_id, "usable_faces": len(usable)},
        fusion={"evidence_face_id": chosen_id, "policy": "unified_forensics_max_evidence"},
        combined_result=_get(chosen, "combined_result"),
        verdict_source="unified_forensics",
        verdict_engine="unified_forensics",
        verdict_reason=verdict_reason,
        available_scores=avail,
        unavailable_models=unavail,
    )


def assess_whole_image(
    predictions: Sequence[Union[FacePrediction, Dict[str, Any]]],
    faces_detected: Optional[int] = None,
    uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
) -> FacePrediction:
    return aggregate_face_ensemble(
        predictions,
        faces_detected=faces_detected,
        uncertainty_threshold=uncertainty_threshold,
    )


class DeepFakeInferenceEngine:
    """Single cohesive deepfake inference engine."""

    def __init__(
        self,
        device: Optional[Union[str, torch.device]] = None,
        uncertainty_threshold: Optional[float] = None,
        auto_load: bool = True,
        load_router: bool = False,
        **_ignored: Any,
    ):
        del load_router
        self.config = load_verdict_config()
        self.device = (
            torch.device(device)
            if device
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.uncertainty_threshold = float(
            uncertainty_threshold
            if uncertainty_threshold is not None
            else self.config.get("uncertainty_threshold", DEFAULT_UNCERTAINTY_THRESHOLD)
        )
        self.active_engine = "unified_forensics"
        self.active_verdict_engine = "unified_forensics"
        self.model_name = "CommunityForensics-ViT + EfficientNet-B0"
        self.checkpoint_path = str(MODEL_PATHS["efficientnet"])

        self.face_detector: Optional[SCRFDFaceDetector] = None
        self.primary_model: Optional[DeepfakeEfficientNetB0] = None
        self.community_vit_model: Optional[CommunityForensicsViTDetector] = None
        self.face_ensemble: Optional[FaceEnsemble] = None
        self._eff_transform = get_eval_transform()

        self.crop_artifacts: Dict[int, FaceCropArtifact] = {}
        self.last_received_tensor_shape: Optional[Tuple[int, ...]] = None

        if auto_load:
            self.load_models()

    @property
    def detector(self) -> Optional[SCRFDFaceDetector]:
        return self.face_detector

    @property
    def is_ready(self) -> bool:
        return (
            self.face_detector is not None
            and self.community_vit_model is not None
            and self.primary_model is not None
        )

    def load_models(self) -> None:
        det_path = MODEL_PATHS["face_detector"]
        if not det_path.exists():
            raise FileNotFoundError(f"SCRFD face detector weight missing: {det_path}")
        self.face_detector = SCRFDFaceDetector(model_path=det_path)

        eff_path = MODEL_PATHS["efficientnet"]
        if not eff_path.exists():
            raise FileNotFoundError(f"EfficientNet-B0 weight missing: {eff_path}")
        self.primary_model, _ = load_efficientnet_model(checkpoint_path=eff_path, device=self.device)
        self.primary_model.eval()

        self.community_vit_model = CommunityForensicsViTDetector(
            device=self.device,
            cache_dir=MODEL_PATHS["community_vit"],
            local_files_only=False,
        )
        self.v4_head = None
        self.v4_rvf10k_indices = None
        if MODEL_PATHS["face_ensemble"].exists():
            self.community_vit_model.load_image_head(MODEL_PATHS["face_ensemble"])
            self.community_vit_model.load_context_head(MODEL_PATHS["face_ensemble"], prefix="context_")
            self.face_ensemble = FaceEnsemble.load(MODEL_PATHS["face_ensemble"])
        if MODEL_PATHS["image_head"].exists():
            self.v4_head, self.v4_rvf10k_indices = self.community_vit_model._read_head(MODEL_PATHS["image_head"])

        logger.info("Unified DeepFakeInferenceEngine loaded on %s", self.device)

    def _decode_image_internal(
        self, image_input: Union[str, Path, bytes, np.ndarray, Image.Image]
    ) -> Tuple[np.ndarray, Image.Image, bool]:
        raw_pil: Optional[Image.Image] = None

        if isinstance(image_input, np.ndarray):
            if image_input.ndim != 3 or image_input.shape[2] not in (3, 4):
                raise InvalidImageError("NumPy image input must have shape (H, W, 3) or (H, W, 4).")
            rgb = (
                cv2.cvtColor(image_input, cv2.COLOR_BGRA2RGBA)
                if image_input.shape[2] == 4
                else cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
            )
            raw_pil = Image.fromarray(rgb)
        elif isinstance(image_input, Image.Image):
            raw_pil = image_input.copy()
        elif isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.exists():
                raise InvalidImageError(f"Image file not found: {path}")
            try:
                raw_pil = Image.open(path)
                raw_pil.load()
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                raise InvalidImageError(f"Cannot decode image file {path}: {exc}") from exc
        elif isinstance(image_input, (bytes, bytearray)):
            if len(image_input) == 0:
                raise InvalidImageError("Image payload is empty.")
            try:
                raw_pil = Image.open(BytesIO(image_input))
                raw_pil.load()
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                raise InvalidImageError(f"Cannot decode image bytes: {exc}") from exc
        else:
            raise InvalidImageError(f"Unsupported image_input type: {type(image_input).__name__}")

        width, height = raw_pil.size
        if width < 10 or height < 10:
            raise InvalidImageError(f"Image dimensions ({width}x{height}) are smaller than minimum 10x10 pixels.")
        if width * height > MAX_DECODED_PIXELS:
            raise ImageTooLargeError(
                f"Decoded image dimensions ({width}x{height}) exceed maximum allowed limit of {MAX_DECODED_PIXELS} pixels."
            )

        if getattr(raw_pil, "is_animated", False):
            raw_pil.seek(0)
        transposed = ImageOps.exif_transpose(raw_pil)

        if transposed.mode.startswith("I") or transposed.mode == "F":
            arr = np.asarray(transposed, dtype=np.float32)
            max_val = float(np.max(arr)) if arr.size else 0.0
            scale = 255.0 / max_val if max_val > 255.0 else 1.0
            rgb_arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
            pil_rgb = Image.fromarray(rgb_arr).convert("RGB")
            cutout = _is_cutout_image(transposed, pil_rgb)
        else:
            pil_rgb = visible_rgb(transposed)
            cutout = _is_cutout_image(transposed, pil_rgb)

        cv_bgr = cv2.cvtColor(np.asarray(pil_rgb), cv2.COLOR_RGB2BGR)
        return cv_bgr, pil_rgb, cutout

    def validate_and_read_image(
        self, image_input: Union[str, Path, bytes, np.ndarray, Image.Image]
    ) -> Tuple[np.ndarray, Image.Image]:
        """Decode image once with EXIF normalization and return (cv2_bgr, pil_rgb)."""
        cv_bgr, pil_rgb, _ = self._decode_image_internal(image_input)
        return cv_bgr, pil_rgb

    def get_gradcam_payload(self, face_id: int = 1, model_name: str = "efficientnet") -> Dict[str, Any]:
        del model_name
        if self.primary_model is None:
            raise RuntimeError("EfficientNet-B0 is not loaded.")
        artifact = self.crop_artifacts.get(face_id)
        if artifact is None:
            raise KeyError(f"No stored crop artifact for face_id={face_id}.")
        tensor = artifact.input_tensor
        if tensor is None:
            tensor = self._eff_transform(artifact.crop_pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = F.softmax(self.primary_model(tensor.to(self.device)), dim=1)[0].detach().cpu()
        pred_idx = int(torch.argmax(probs).item())
        return {
            "face_id": face_id,
            "model": self.primary_model,
            "input_tensor": tensor,
            "crop_bgr": artifact.crop_bgr,
            "crop_pil": artifact.crop_pil,
            "face_crop_bgr": artifact.crop_bgr,
            "face_crop_pil": artifact.crop_pil,
            "transform": self._eff_transform,
            "target_layer": self.primary_model.get_target_layer_for_gradcam(),
            "predicted_class": CLASS_NAMES[pred_idx],
            "predicted_class_idx": pred_idx,
        }

    def detect_and_crop_faces(
        self,
        cv_bgr: np.ndarray,
        crop_margin: float = DEFAULT_CONTEXT_MARGIN,
    ) -> List[FaceCropArtifact]:
        if self.face_detector is None:
            return []
        detections = self.face_detector.detect(cv_bgr)
        artifacts: List[FaceCropArtifact] = []
        for idx, det in enumerate(detections, start=1):
            box = tuple(int(v) for v in det["box"])
            det_score = float(det.get("score", 0.0))
            trunc_ratio = float(det.get("truncation_ratio", 1.0))
            crop_bgr, _ = crop_face_with_controlled_margin(cv_bgr, box, margin_ratio=crop_margin)
            is_usable, quality_reason = validate_face_quality(
                crop_bgr,
                detection_score=det_score,
                original_image_shape=cv_bgr.shape,
                box=box,
                truncation_ratio=trunc_ratio,
            )
            artifacts.append(
                FaceCropArtifact(
                    face_id=idx,
                    box=box,
                    crop_bgr=crop_bgr,
                    crop_pil=_pil_from_bgr(crop_bgr),
                    detection_score=det_score,
                    is_usable=is_usable,
                    quality_reason=quality_reason,
                )
            )
        return artifacts

    def _predict_efficientnet_batch(
        self, crop_pils: Sequence[Image.Image]
    ) -> Tuple[List[Dict[str, Any]], List[torch.Tensor]]:
        if self.primary_model is None or not crop_pils:
            return [], []
        tensors = [self._eff_transform(img) for img in crop_pils]
        batch = torch.stack(tensors).to(self.device)
        self.last_received_tensor_shape = (1, *tuple(tensors[0].shape))
        with torch.no_grad():
            probs = F.softmax(self.primary_model(batch), dim=1).detach().cpu().numpy()
        fake_idx = CLASS_NAMES.index("FAKE")
        results: List[Dict[str, Any]] = []
        for row in probs:
            results.append(_build_model_entry(float(row[fake_idx])))
        return results, [t.unsqueeze(0) for t in tensors]

    def _run_gradcam_for_face(
        self,
        crop_pil: Image.Image,
        input_tensor: torch.Tensor,
        target_verdict: str,
        save_outputs: bool,
        session_dir: Optional[Path],
        face_id: int,
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        if self.primary_model is None:
            return None, None, None
        try:
            from src.explainability.gradcam import GradCAM
            from src.explainability.visualizer import GradCAMVisualizer
        except Exception as exc:
            logger.warning("Grad-CAM utilities unavailable: %s", exc)
            return None, None, None

        try:
            with GradCAM(self.primary_model, device=self.device) as cam:
                cam_result = cam.generate(
                    input_tensor.to(self.device),
                    target_class="predicted",
                    target_size=crop_pil.size,
                )
                if float(cam_result.heatmap.max()) <= 0.0 and target_verdict in ("FAKE", "REAL"):
                    fallback_class = "fake" if target_verdict == "FAKE" else "real"
                    cam_result = cam.generate(
                        input_tensor.to(self.device),
                        target_class=fallback_class,
                        target_size=crop_pil.size,
                    )

            vis = GradCAMVisualizer()
            heatmap_rgb = vis.apply_colormap(cam_result.heatmap)
            overlay_pil = vis.create_overlay(crop_pil, cam_result.heatmap, alpha=0.65)
            heatmap_b64 = _encode_data_url_jpeg_rgb(heatmap_rgb)
            overlay_b64 = _encode_data_url_jpeg_rgb(np.asarray(overlay_pil))

            saved_path: Optional[str] = None
            if save_outputs and session_dir is not None:
                out_dir = session_dir / "gradcam"
                out_dir.mkdir(parents=True, exist_ok=True)
                target = out_dir / f"face_{face_id}_overlay.png"
                overlay_pil.save(target)
                saved_path = str(target)
            return heatmap_b64, overlay_b64, saved_path
        except Exception as exc:
            logger.warning("Grad-CAM failed on face %d: %s", face_id, exc)
            return None, None, None

    def predict_image(
        self,
        image_input: Union[str, Path, bytes, np.ndarray, Image.Image],
        model_name: str = "efficientnet",
        uncertainty_threshold: Optional[float] = None,
        include_crops: bool = True,
        include_gradcam: bool = False,
        save_outputs: bool = False,
        crop_margin: float = DEFAULT_CONTEXT_MARGIN,
        output_dir: Optional[Union[str, Path]] = None,
        session_id: Optional[str] = None,
    ) -> ImageInferenceResult:
        del model_name
        start_time = time.perf_counter()
        threshold = float(
            self.uncertainty_threshold if uncertainty_threshold is None else uncertainty_threshold
        )
        self.crop_artifacts = {}
        self.last_received_tensor_shape = None
        cv_bgr, pil_rgb, is_cutout = self._decode_image_internal(image_input)
        face_items = self.detect_and_crop_faces(cv_bgr, crop_margin=crop_margin)
        faces_detected = len(face_items)

        sid = session_id or uuid.uuid4().hex[:12]
        session_dir: Optional[Path] = None
        if save_outputs:
            base_out = Path(output_dir) if output_dir else (OUTPUTS_DIR / "web_sessions")
            session_dir = base_out / sid

        if faces_detected == 0:
            final_pred = aggregate_face_ensemble([], faces_detected=0, uncertainty_threshold=threshold)
            return ImageInferenceResult(
                status="no_face_detected",
                faces_detected=0,
                model_name=self.model_name,
                checkpoint_path=self.checkpoint_path,
                execution_device=str(self.device),
                uncertainty_threshold=threshold,
                message="Face cannot be found.",
                predictions=[],
                final_prediction=final_pred,
                verdict="NO_FACE",
                verdict_reason="no_face_detected",
                available_scores={},
                unavailable_models=[],
                processing_time_ms=(time.perf_counter() - start_time) * 1000.0,
                is_cutout=is_cutout,
            )

        usable_crop_pils: List[Image.Image] = []
        usable_face_ids: List[int] = []
        for art in face_items:
            self.crop_artifacts[art.face_id] = art
            if art.is_usable:
                usable_face_ids.append(art.face_id)
                usable_crop_pils.append(art.crop_pil)

        # Run single batched CommunityForensicsViT forward pass: [full_image, *usable_crops]
        authenticity_full: Dict[str, Any] = {"status": "unavailable"}
        community_full: Dict[str, Any] = {"status": "unavailable"}
        crop_vit_outputs: Dict[int, Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = {}

        if usable_crop_pils and self.community_vit_model is not None:
            all_inputs = [pil_rgb, *usable_crop_pils]
            with torch.inference_mode():
                features = self.community_vit_model.image_features(all_inputs)
                raw_probs = torch.sigmoid(self.community_vit_model.model.classifier(features)[:, 0]).detach().cpu().tolist()
                full_feat = features[:1]

                community_full = _build_model_entry(float(raw_probs[0]))
                if self.community_vit_model.image_head is not None:
                    af = CommunityForensicsViTDetector._score_head(
                        self.community_vit_model.image_head,
                        self.community_vit_model.rvf10k_indices,
                        full_feat,
                        "image",
                    )
                    authenticity_full = _build_model_entry(
                        float(af["probabilities"]["FAKE"]),
                        rvf10k_scores=af.get("rvf10k_scores"),
                    )

                for pos, fid in enumerate(usable_face_ids):
                    crop_feat = features[pos + 1 : pos + 2]
                    pair_feat = torch.cat((full_feat, crop_feat), dim=0)
                    comm_crop = _build_model_entry(float(raw_probs[pos + 1]))

                    if self.community_vit_model.image_head is not None:
                        auth_raw = CommunityForensicsViTDetector._score_head(
                            self.community_vit_model.image_head,
                            self.community_vit_model.rvf10k_indices,
                            crop_feat,
                            "face",
                        )
                        auth_entry = _build_model_entry(
                            float(auth_raw["probabilities"]["FAKE"]),
                            rvf10k_scores=auth_raw.get("rvf10k_scores"),
                        )
                    else:
                        auth_entry = comm_crop

                    if self.community_vit_model.context_head is not None:
                        pc_raw = CommunityForensicsViTDetector._score_head(
                            self.community_vit_model.context_head,
                            self.community_vit_model.context_family_indices,
                            pair_feat,
                            "image_and_face",
                        )
                        pc_entry = _build_model_entry(
                            float(pc_raw["probabilities"]["FAKE"]),
                            rvf10k_scores=pc_raw.get("rvf10k_scores"),
                            context_face_id=fid,
                        )
                    else:
                        pc_entry = {"status": "unavailable"}

                    if getattr(self, "v4_head", None) is not None:
                        v4_raw = CommunityForensicsViTDetector._score_head(
                            self.v4_head,
                            self.v4_rvf10k_indices,
                            pair_feat,
                            "image",
                        )
                        v4_entry = _build_model_entry(
                            float(v4_raw["probabilities"]["FAKE"]),
                            rvf10k_scores=v4_raw.get("rvf10k_scores"),
                            context_face_id=fid,
                        )
                    else:
                        v4_entry = {"status": "unavailable"}

                    crop_vit_outputs[fid] = (pc_entry, auth_entry, comm_crop, v4_entry)

        eff_outputs, eff_tensors = self._predict_efficientnet_batch(usable_crop_pils)
        eff_by_fid = {
            fid: eff_outputs[pos]
            for pos, fid in enumerate(usable_face_ids)
            if pos < len(eff_outputs)
        }
        tensor_by_fid = {
            fid: eff_tensors[pos]
            for pos, fid in enumerate(usable_face_ids)
            if pos < len(eff_tensors)
        }
        for fid, tensor in tensor_by_fid.items():
            self.crop_artifacts[fid].input_tensor = tensor

        predictions: List[FacePrediction] = []
        usable_count = 0

        for art in face_items:
            fid = art.face_id
            crop_b64 = _encode_data_url_jpeg(art.crop_bgr) if include_crops else None
            crop_path: Optional[str] = None
            if save_outputs and session_dir is not None:
                crops_dir = session_dir / "crops"
                crops_dir.mkdir(parents=True, exist_ok=True)
                target_crop = crops_dir / f"face_{fid}.jpg"
                cv2.imwrite(str(target_crop), art.crop_bgr)
                crop_path = str(target_crop)

            if not art.is_usable:
                q_reason = art.quality_reason or "face_not_usable"
                predictions.append(
                    FacePrediction(
                        face_id=fid,
                        label="INCONCLUSIVE",
                        score=None,
                        box=list(art.box),
                        reason=q_reason,
                        quality_reason=q_reason,
                        verdict_reason=q_reason,
                        face_crop_base64=crop_b64,
                        crop_path=crop_path,
                    )
                )
                continue

            usable_count += 1
            pc_entry, auth_entry, comm_entry, v4_entry = crop_vit_outputs.get(
                fid,
                (
                    {"status": "unavailable"},
                    {"status": "unavailable"},
                    {"status": "unavailable"},
                    {"status": "unavailable"},
                ),
            )
            eff_entry = eff_by_fid.get(fid, {"status": "unavailable"})
            models_dict: Dict[str, Dict[str, Any]] = {
                "portrait_context": pc_entry,
                "authenticity": auth_entry,
                "community_vit": comm_entry,
                "efficientnet": eff_entry,
            }
            if v4_entry.get("status") == "ok":
                models_dict["v4_image"] = v4_entry
            if is_cutout:
                models_dict["authenticity_full"] = authenticity_full
                models_dict["community_vit_full"] = community_full

            er = ensemble_face_result(
                models_dict,
                ensemble=None,
                threshold=threshold,
                is_cutout=is_cutout,
            )
            fake_p = er["fake_score"]
            probs = (
                None
                if fake_p is None
                else {"FAKE": round(fake_p, 4), "REAL": round(1.0 - fake_p, 4)}
            )

            hm_b64: Optional[str] = None
            ov_b64: Optional[str] = None
            gc_path: Optional[str] = None
            if include_gradcam and fid in tensor_by_fid:
                hm_b64, ov_b64, gc_path = self._run_gradcam_for_face(
                    crop_pil=art.crop_pil,
                    input_tensor=tensor_by_fid[fid],
                    target_verdict=er["label"],
                    save_outputs=save_outputs,
                    session_dir=session_dir,
                    face_id=fid,
                )

            details: Dict[str, Any] = {
                "is_cutout": is_cutout,
                "threshold": threshold,
                "adjusted_scores": {k: round(v, 4) for k, v in er["input_scores"].items()},
            }

            predictions.append(
                FacePrediction(
                    face_id=fid,
                    label=er["label"],
                    score=er["score"],
                    box=list(art.box),
                    probabilities=probs,
                    reason=None if er["label"] in ("REAL", "FAKE") else er["reason"],
                    face_crop_base64=crop_b64,
                    gradcam_heatmap_base64=hm_b64,
                    gradcam_overlay_base64=ov_b64,
                    efficientnet=eff_entry,
                    community_vit=comm_entry,
                    authenticity=auth_entry,
                    portrait_context=pc_entry,
                    verdict_details=details,
                    fusion={"policy": "unified_forensics", "evidence_face_id": fid},
                    combined_result=er,
                    verdict_source="unified_forensics",
                    verdict_engine="unified_forensics",
                    verdict_reason=er["reason"],
                    available_scores={k: round(v, 4) for k, v in er["input_scores"].items()},
                    unavailable_models=er["unavailable_models"],
                    crop_path=crop_path,
                    gradcam_path=gc_path,
                )
            )

        final_pred = aggregate_face_ensemble(
            predictions,
            faces_detected=faces_detected,
            uncertainty_threshold=threshold,
        )
        overall_status = "success" if final_pred.label in ("REAL", "FAKE") else "inconclusive"
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return ImageInferenceResult(
            status=overall_status,
            faces_detected=faces_detected,
            model_name=self.model_name,
            checkpoint_path=self.checkpoint_path,
            execution_device=str(self.device),
            uncertainty_threshold=threshold,
            message=f"Analyzed {faces_detected} face(s); verdict={final_pred.label}.",
            predictions=predictions,
            final_prediction=final_pred,
            active_verdict_engine="unified_forensics",
            verdict_source="unified_forensics",
            verdict=final_pred.label,
            verdict_reason=final_pred.verdict_reason,
            available_scores=final_pred.available_scores,
            unavailable_models=final_pred.unavailable_models,
            processing_time_ms=elapsed_ms,
            is_cutout=is_cutout,
        )
